"""Single-process live orchestrator for the local 5-minute stock intelligence stack."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import signal
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

from config import AppConfig, load_config
from data.market_feed import MarketFeedManager
from data.storage import StorageManager
from data.text_feeds import TextFeedManager
from engines.dossier_llm import DossierEngine
from engines.predictor import FiveMinutePredictor
from engines.sentiment_scorer import SentimentScorer
from pipeline.feature_builder import build_live_feature_row
from ui.dashboard import LiveDashboard

logger = logging.getLogger("main")


def _configure_logging(log_file: Path, level_name: str = "INFO") -> None:
    """Configure rotating file logs + console output before workers start."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Reduce noisy third-party HTTP/telemetry logs during live operation.
    for noisy in ("httpx", "httpcore", "urllib3", "websockets", "yfinance"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class TradingApp:
    """Coordinates storage, feeds, AI engines, predictor, and live dashboard."""

    def __init__(
        self,
        cfg: AppConfig,
        enable_ui: bool = True,
        enable_llm: bool = True,
        skip_warmup: bool = False,
    ) -> None:
        self.cfg = cfg
        self.enable_ui = enable_ui
        self.enable_llm = enable_llm
        self.skip_warmup = skip_warmup

        self._shutdown_event = asyncio.Event()
        self.storage: Optional[StorageManager] = None
        self.sentiment_scorer: Optional[SentimentScorer] = None
        self.dossier_engine: Optional[DossierEngine] = None
        self.predictor: Optional[FiveMinutePredictor] = None
        self.market_feed: Optional[MarketFeedManager] = None
        self.text_feeds: Optional[TextFeedManager] = None
        self.dashboard: Optional[LiveDashboard] = None

    def request_shutdown(self, reason: str = "signal") -> None:
        """Thread-safe trigger to initiate graceful async teardown."""
        if not self._shutdown_event.is_set():
            logger.info("Shutdown requested (%s). Stopping background workers...", reason)
            self._shutdown_event.set()

    # ------------------------------------------------------------------
    # 1. Event Fan-Out Handlers (Engines <-> Dashboard)
    # ------------------------------------------------------------------

    async def _on_bar_close(self, symbol: str, bar_dict: dict[str, Any]) -> None:
        if self.dashboard is not None:
            self.dashboard.on_bar_close(symbol, bar_dict)
        if self.predictor is not None:
            await self.predictor.handle_bar_close(symbol, bar_dict)

    async def _on_prediction(self, symbol: str, prediction: dict[str, Any]) -> None:
        if self.dashboard is not None:
            self.dashboard.on_prediction(symbol, prediction)

    async def _on_sentiment_shock(self, symbol: str, payload: dict[str, Any]) -> None:
        if self.dashboard is not None:
            self.dashboard.on_sentiment_shock(symbol, payload)
        if self.dossier_engine is not None:
            await self.dossier_engine.handle_sentiment_shock(symbol, payload)

    async def _on_dossier_updated(self, symbol: str, snapshot: dict[str, Any]) -> None:
        if self.dashboard is not None:
            self.dashboard.on_dossier_updated(symbol, snapshot)

    # ------------------------------------------------------------------
    # 2. Initialization & Parallel Startup Warm-Up
    # ------------------------------------------------------------------

    def _initialize_components(self) -> None:
        """Open DuckDB/LanceDB and load VRAM/RAM models once."""
        cfg = self.cfg
        all_market_symbols = sorted(set(cfg.target_symbols) | set(cfg.benchmark_symbols))

        logger.info(
            "Initializing stack | Targets=%s | Benchmarks=%s | LLM=%s | UI=%s",
            ",".join(cfg.target_symbols),
            ",".join(cfg.benchmark_symbols),
            "ON" if self.enable_llm else "OFF",
            "ON" if self.enable_ui else "OFF",
        )

        # 1. Shared DuckDB + LanceDB storage
        self.storage = StorageManager(
            duckdb_path=cfg.duckdb_path,
            lancedb_dir=cfg.lancedb_dir,
            embedding_dim=cfg.embedding_dim,
            duckdb_memory_limit=cfg.duckdb_memory_limit,
            duckdb_threads=cfg.duckdb_threads,
        )

        # 2. Fast GPU-resident financial sentiment scorer (Loop 2A)
        self.sentiment_scorer = SentimentScorer(
            storage=self.storage,
            config=cfg.sentiment,
            on_sentiment_shock=self._on_sentiment_shock,
        )

        # 3. Slow RAG + Ollama company dossier engine (Loop 1)
        embed_fn = None
        if self.enable_llm:
            self.dossier_engine = DossierEngine(
                storage=self.storage,
                symbols=list(cfg.target_symbols),
                config=cfg.dossier,
                on_dossier_updated=self._on_dossier_updated,
            )
            embed_fn = self.dossier_engine.embed_documents

        # 4. Calibrated 5-minute LightGBM predictor (Loop 2B)
        bound_feature_builder = functools.partial(
            build_live_feature_row,
            config=cfg.feature,
        )
        self.predictor = FiveMinutePredictor(
            storage=self.storage,
            target_symbols=cfg.target_symbols,
            config=cfg.predictor,
            sentiment_scorer=self.sentiment_scorer,
            feature_builder_fn=bound_feature_builder,
            on_prediction=self._on_prediction,
        )

        # 5. Market price WebSocket + REST manager (targets + SPY/QQQ benchmarks)
        self.market_feed = MarketFeedManager(
            storage=self.storage,
            symbols=all_market_symbols,
            alpaca_api_key=cfg.alpaca_api_key,
            alpaca_secret_key=cfg.alpaca_secret_key,
            massive_api_key=cfg.massive_api_key,
            alpaca_feed=cfg.alpaca_feed,
            on_bar_close=self._on_bar_close,
            grace_seconds=cfg.bar_grace_seconds,
        )

        # 6. News, social, and SEC EDGAR pollers (targets only to conserve free API quota)
        self.text_feeds = TextFeedManager(
            storage=self.storage,
            symbols=list(cfg.target_symbols),
            config=cfg.text_feeds,
            on_news_batch=self.sentiment_scorer.handle_news_batch,
            embed_fn=embed_fn,
        )

        # 7. Rich live terminal UI
        if self.enable_ui:
            self.dashboard = LiveDashboard(
                storage=self.storage,
                symbols=cfg.target_symbols,
                config=cfg.dashboard,
                sentiment_scorer=self.sentiment_scorer,
            )

    async def _run_startup_warmup(self) -> None:
        """Warm up recent 5m bars and initial SEC/profile chunks before Loop 1 fires."""
        if self.skip_warmup:
            logger.info("Skipping startup warm-up (--skip-warmup).")
            return

        logger.info(
            "Running startup warm-up (Alpaca %dd 5m bars + company fundamentals)...",
            self.cfg.warmup_days,
        )
        warmup_coros = []

        if self.market_feed is not None:
            warmup_coros.append(
                asyncio.to_thread(
                    self.market_feed.warmup_recent_bars_alpaca,
                    None,
                    self.cfg.warmup_days,
                )
            )

        if self.text_feeds is not None and self.enable_llm:
            for sym in self.cfg.target_symbols:
                warmup_coros.append(
                    asyncio.to_thread(
                        self.text_feeds.refresh_company_fundamentals,
                        sym,
                        1,
                    )
                )

        if warmup_coros:
            results = await asyncio.gather(*warmup_coros, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception):
                    logger.warning("Startup warm-up step reported an error: %s", res)

    # ------------------------------------------------------------------
    # 3. Supervised Execution & Graceful Teardown
    # ------------------------------------------------------------------

    async def _supervise(self, name: str, coro: Any) -> None:
        """Wrap a long-lived worker so unexpected crashes are logged clearly."""
        try:
            await coro
        except asyncio.CancelledError:
            logger.debug("Worker '%s' cancelled.", name)
            raise
        except Exception as exc:
            logger.exception("Worker '%s' crashed: %s", name, exc)
            if self.dashboard is not None:
                self.dashboard.set_status(name, "ERR")
                self.dashboard.add_event(f"{name} worker failed: {exc}", level="ERROR")

    async def run(self) -> None:
        """Main async lifecycle: init -> warm-up -> concurrent workers -> clean exit."""
        if not self.cfg.alpaca_api_key or not self.cfg.alpaca_secret_key:
            raise ValueError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env before running main.py."
            )

        try:
            self._initialize_components()
            await self._run_startup_warmup()

            tasks: list[asyncio.Task[Any]] = []
            if self.market_feed is not None:
                tasks.append(
                    asyncio.create_task(
                        self._supervise("Market", self.market_feed.start_live_stream()),
                        name="worker_market_feed",
                    )
                )
            if self.text_feeds is not None:
                tasks.append(
                    asyncio.create_task(
                        self._supervise("News", self.text_feeds.start_polling()),
                        name="worker_text_feeds",
                    )
                )
            if self.dossier_engine is not None:
                tasks.append(
                    asyncio.create_task(
                        self._supervise(
                            "LLM",
                            self.dossier_engine.start_loop(run_immediately=True),
                        ),
                        name="worker_dossier_llm",
                    )
                )
            if self.dashboard is not None:
                tasks.append(
                    asyncio.create_task(
                        self._supervise("UI", self.dashboard.start()),
                        name="worker_dashboard",
                    )
                )

            logger.info("All live workers started (%d active tasks). Press Ctrl+C to stop.", len(tasks))

            # Wait until a shutdown signal fires (or all worker tasks exit unexpectedly).
            shutdown_waiter = asyncio.create_task(
                self._shutdown_event.wait(), name="shutdown_waiter"
            )
            all_waiters = tasks + [shutdown_waiter]
            done, _ = await asyncio.wait(all_waiters, return_when=asyncio.FIRST_COMPLETED)

            if shutdown_waiter not in done:
                logger.warning("A core worker exited unexpectedly; initiating shutdown.")
            else:
                shutdown_waiter.cancel()

            await self._stop_workers(tasks)
        finally:
            self._cleanup_resources()

    async def _stop_workers(self, tasks: list[asyncio.Task[Any]]) -> None:
        """Signal every async worker to stop gracefully, then cancel any stragglers."""
        stop_coros = []
        if self.dashboard is not None:
            stop_coros.append(self.dashboard.stop())
        if self.market_feed is not None:
            stop_coros.append(self.market_feed.stop_live_stream())
        if self.text_feeds is not None:
            stop_coros.append(self.text_feeds.stop_polling())
        if self.dossier_engine is not None:
            stop_coros.append(self.dossier_engine.stop_loop())

        if stop_coros:
            await asyncio.gather(*stop_coros, return_exceptions=True)

        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=8.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    def _cleanup_resources(self) -> None:
        """Unload GPU weights and close DuckDB root connection cleanly."""
        if self.sentiment_scorer is not None:
            try:
                self.sentiment_scorer.unload()
            except Exception as exc:
                logger.warning("Error unloading SentimentScorer: %s", exc)

        if self.dossier_engine is not None:
            try:
                self.dossier_engine.unload()
            except Exception as exc:
                logger.warning("Error unloading DossierEngine: %s", exc)

        if self.storage is not None:
            try:
                self.storage.close()
            except Exception as exc:
                logger.warning("Error closing StorageManager: %s", exc)

        logger.info("Shutdown complete.")


def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    app: TradingApp,
) -> None:
    """Register Windows- and POSIX-safe signal handlers for Ctrl+C / PyCharm Stop."""

    def _handler(signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name
        loop.call_soon_threadsafe(app.request_shutdown, sig_name)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass

    if hasattr(signal, "SIGBREAK"):
        try:
            signal.signal(signal.SIGBREAK, _handler)  # type: ignore[attr-defined]
        except (ValueError, OSError):
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local 5-minute stock intelligence & RAG forecasting system."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Override target stock ticker(s) from config.py (e.g., --symbols NVDA).",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Disable the Rich terminal dashboard and stream plain logs to stdout.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Loop 1 (BGE embeddings/reranker + Ollama dossier) to run fast Loop 2 only.",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip initial Alpaca REST bar warm-up and startup SEC/profile refresh.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity from config.py.",
    )
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> None:
    cfg = load_config(symbols_override=args.symbols)
    _configure_logging(
        log_file=cfg.log_file,
        level_name=args.log_level or cfg.log_level,
    )

    app = TradingApp(
        cfg=cfg,
        enable_ui=not args.no_ui,
        enable_llm=not args.no_llm,
        skip_warmup=args.skip_warmup,
    )
    _install_signal_handlers(asyncio.get_running_loop(), app)
    await app.run()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()