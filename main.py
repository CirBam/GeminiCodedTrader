"""Single-process live orchestrator with native CustomTkinter GUI + async backend."""

from __future__ import annotations

import argparse
import asyncio
import functools
import logging
import signal
import sys
import threading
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
from ui.dashboard import StockDashboardGUI

logger = logging.getLogger("main")


def _configure_logging(
    log_file: Path,
    level_name: str = "INFO",
    log_to_console: bool = True,
) -> None:
    """Configure rotating file logs + optional console output."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, level_name.upper(), logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()

    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    for noisy in ("httpx", "httpcore", "urllib3", "websockets", "yfinance"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class TradingApp:
    """Asyncio backend coordinating storage, feeds, AI engines, and predictor."""

    def __init__(
        self,
        cfg: AppConfig,
        dashboard: Optional[StockDashboardGUI] = None,
        enable_llm: bool = True,
        skip_warmup: bool = False,
    ) -> None:
        self.cfg = cfg
        self.dashboard = dashboard
        self.enable_llm = enable_llm
        self.skip_warmup = skip_warmup

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._shutdown_event: Optional[asyncio.Event] = None
        self._switch_locks: dict[str, asyncio.Lock] = {}

        self.storage: Optional[StorageManager] = None
        self.sentiment_scorer: Optional[SentimentScorer] = None
        self.dossier_engine: Optional[DossierEngine] = None
        self.predictor: Optional[FiveMinutePredictor] = None
        self.market_feed: Optional[MarketFeedManager] = None
        self.text_feeds: Optional[TextFeedManager] = None

    def request_shutdown(self, reason: str = "signal") -> None:
        """Thread-safe trigger to initiate graceful async teardown."""
        loop = self._loop
        ev = self._shutdown_event
        if loop is None or ev is None or loop.is_closed():
            return

        def _set() -> None:
            if not ev.is_set():
                logger.info("Shutdown requested (%s). Stopping background workers...", reason)
                ev.set()

        loop.call_soon_threadsafe(_set)

    def submit_select_symbol(self, symbol: str) -> None:
        """Thread-safe bridge invoked by the GUI stock dropdown/button."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.select_symbol(symbol), loop)

    def submit_manual_refresh(self, symbol: str) -> None:
        """Thread-safe bridge invoked by the GUI 'Refresh Now' button."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self.refresh_symbol_now(symbol), loop)

    # ------------------------------------------------------------------
    # 1. Dynamic Stock Selection & On-Demand Refresh
    # ------------------------------------------------------------------

    def _get_switch_lock(self, symbol: str) -> asyncio.Lock:
        lock = self._switch_locks.get(symbol)
        if lock is None:
            lock = asyncio.Lock()
            self._switch_locks[symbol] = lock
        return lock

    async def select_symbol(self, symbol: str) -> None:
        """Dynamically add & warm up any newly chosen stock without restarting."""
        sym = symbol.strip().upper()
        if not sym or self.storage is None:
            return

        lock = self._get_switch_lock(sym)
        async with lock:
            is_new = False

            # 1. Register across all live modules
            if self.market_feed is not None and sym not in self.market_feed.symbols:
                self.market_feed.symbols.append(sym)
                is_new = True
                stream = getattr(self.market_feed, "_stream", None)
                if stream is not None:
                    try:
                        stream.subscribe_bars(self.market_feed._handle_minute_bar, sym)
                        stream.subscribe_updated_bars(self.market_feed._handle_minute_bar, sym)
                    except Exception as exc:
                        logger.debug("Deferred WebSocket subscribe for %s: %s", sym, exc)

            if self.text_feeds is not None and sym not in self.text_feeds.symbols:
                self.text_feeds.symbols.append(sym)
                is_new = True

            if self.dossier_engine is not None and sym not in self.dossier_engine.symbols:
                self.dossier_engine.symbols.append(sym)
                is_new = True

            if self.predictor is not None and sym not in self.predictor.target_symbols:
                self.predictor.target_symbols.append(sym)
                await asyncio.to_thread(self.predictor.load_model, sym, True)
                is_new = True

            if not is_new:
                if self.dashboard is not None:
                    self.dashboard.notify_symbol_loaded(sym)
                return

            logger.info("Loading newly selected ticker %s (bars, news, profile, dossier)...", sym)

            # 2. Parallel warm-up for the newly selected ticker
            tasks = []
            if self.market_feed is not None:
                tasks.append(
                    asyncio.to_thread(
                        self.market_feed.warmup_recent_bars_alpaca,
                        [sym],
                        self.cfg.warmup_days,
                    )
                )
            if self.text_feeds is not None and self.enable_llm:
                tasks.append(
                    asyncio.to_thread(self.text_feeds.refresh_company_fundamentals, sym, 1)
                )

            if tasks:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for r in results:
                    if isinstance(r, Exception):
                        logger.warning("Warm-up step failed for %s: %s", sym, r)

            # Pull breaking headlines & run immediate prediction on latest bar if available
            await self._pull_quick_news_and_predict(sym)

            if self.dashboard is not None:
                self.dashboard.notify_symbol_loaded(sym)

            # Trigger Loop 1 LLM dossier in the background if enabled
            if self.dossier_engine is not None:
                try:
                    await self.dossier_engine.refresh_symbol(sym)
                except Exception as exc:
                    logger.warning("Initial LLM dossier failed for %s: %s", sym, exc)

    async def refresh_symbol_now(self, symbol: str) -> None:
        """Pull latest Alpaca bars + news + prediction immediately on user click."""
        sym = symbol.strip().upper()
        if not sym or self.storage is None:
            return

        if self.market_feed is not None:
            try:
                await asyncio.to_thread(
                    self.market_feed.warmup_recent_bars_alpaca,
                    [sym],
                    2,
                )
            except Exception as exc:
                logger.warning("Manual bar refresh failed for %s: %s", sym, exc)

        await self._pull_quick_news_and_predict(sym)
        if self.dashboard is not None:
            self.dashboard.notify_symbol_loaded(sym)

    async def _pull_quick_news_and_predict(self, sym: str) -> None:
        if self.text_feeds is not None and getattr(self.text_feeds, "_http", None) is not None:
            try:
                items = await self.text_feeds.fetch_finnhub_news(lookback_days=2)
                if items:
                    await self.text_feeds._dispatch_news_batch(items)
            except Exception as exc:
                logger.debug("Quick news pull skipped for %s: %s", sym, exc)

        if self.predictor is not None and self.storage is not None:
            bars = await asyncio.to_thread(self.storage.get_recent_bars, sym, 5)
            if not bars.empty:
                latest_ts = bars.iloc[-1]["ts"]
                await asyncio.to_thread(self.predictor.predict_bar, sym, latest_ts, True)

    # ------------------------------------------------------------------
    # 2. Event Fan-Out Handlers (Engines <-> GUI)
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
    # 3. Initialization & Parallel Startup Warm-Up
    # ------------------------------------------------------------------

    def _initialize_components(self) -> None:
        cfg = self.cfg
        all_market_symbols = sorted(set(cfg.target_symbols) | set(cfg.benchmark_symbols))

        logger.info(
            "Initializing stack | Targets=%s | Benchmarks=%s | LLM=%s | GUI=%s",
            ",".join(cfg.target_symbols),
            ",".join(cfg.benchmark_symbols),
            "ON" if self.enable_llm else "OFF",
            "ON" if self.dashboard is not None else "OFF",
        )

        self.storage = StorageManager(
            duckdb_path=cfg.duckdb_path,
            lancedb_dir=cfg.lancedb_dir,
            embedding_dim=cfg.embedding_dim,
            duckdb_memory_limit=cfg.duckdb_memory_limit,
            duckdb_threads=cfg.duckdb_threads,
        )

        self.sentiment_scorer = SentimentScorer(
            storage=self.storage,
            config=cfg.sentiment,
            on_sentiment_shock=self._on_sentiment_shock,
        )

        embed_fn = None
        if self.enable_llm:
            self.dossier_engine = DossierEngine(
                storage=self.storage,
                symbols=list(cfg.target_symbols),
                config=cfg.dossier,
                on_dossier_updated=self._on_dossier_updated,
            )
            embed_fn = self.dossier_engine.embed_documents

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

        self.text_feeds = TextFeedManager(
            storage=self.storage,
            symbols=list(cfg.target_symbols),
            config=cfg.text_feeds,
            on_news_batch=self.sentiment_scorer.handle_news_batch,
            embed_fn=embed_fn,
        )

        if self.dashboard is not None:
            self.dashboard.attach_backend(
                storage=self.storage,
                sentiment_scorer=self.sentiment_scorer,
            )

    async def _run_startup_warmup(self) -> None:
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

        # Generate an immediate prediction on the latest warm-up bar if model is present.
        if self.predictor is not None and self.storage is not None:
            for sym in self.cfg.target_symbols:
                bars = await asyncio.to_thread(self.storage.get_recent_bars, sym, 5)
                if not bars.empty:
                    await asyncio.to_thread(
                        self.predictor.predict_bar, sym, bars.iloc[-1]["ts"], True
                    )

        if self.dashboard is not None:
            self.dashboard.notify_symbol_loaded(self.cfg.target_symbols[0])

    # ------------------------------------------------------------------
    # 4. Supervised Async Execution & Graceful Teardown
    # ------------------------------------------------------------------

    async def _supervise(self, name: str, coro: Any) -> None:
        try:
            await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Worker '%s' crashed: %s", name, exc)
            if self.dashboard is not None:
                self.dashboard.set_status(name, "ERR")
                self.dashboard.add_event(f"{name} worker failed: {exc}", level="ERROR")

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._shutdown_event = asyncio.Event()

        if not self.cfg.alpaca_api_key or not self.cfg.alpaca_secret_key:
            msg = "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in .env before running."
            logger.error(msg)
            if self.dashboard is not None:
                self.dashboard.add_event(msg, level="ERROR")
                await self._shutdown_event.wait()
                return
            raise ValueError(msg)

        try:
            await asyncio.to_thread(self._initialize_components)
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
                if self.dashboard is not None:
                    self.dashboard.set_status("News", "LIVE")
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
            elif self.dashboard is not None:
                self.dashboard.set_status("LLM", "OFF")

            logger.info("All background workers started (%d active tasks).", len(tasks))

            shutdown_waiter = asyncio.create_task(
                self._shutdown_event.wait(), name="shutdown_waiter"
            )
            done, _ = await asyncio.wait(
                tasks + [shutdown_waiter], return_when=asyncio.FIRST_COMPLETED
            )
            if shutdown_waiter in done:
                pass
            else:
                shutdown_waiter.cancel()

            await self._stop_workers(tasks)
        finally:
            self._cleanup_resources()

    async def _stop_workers(self, tasks: list[asyncio.Task[Any]]) -> None:
        stop_coros = []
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

        logger.info("Backend shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the local 5-minute stock intelligence desktop GUI & RAG engine."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Override target stock ticker(s) from config.py (e.g., --symbols NVDA AAPL).",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run headless without opening the desktop GUI window (logs to stdout).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Loop 1 (BGE embeddings/reranker + Ollama dossier).",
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


def _run_with_gui(cfg: AppConfig, args: argparse.Namespace) -> None:
    """Launch CustomTkinter GUI on main thread + TradingApp asyncio in background thread."""
    # Keep console clean when GUI is active (full logs go to logs/trading_ai.log + GUI footer).
    _configure_logging(
        log_file=cfg.log_file,
        level_name=args.log_level or cfg.log_level,
        log_to_console=False,
    )

    app_holder: dict[str, TradingApp] = {}

    gui = StockDashboardGUI(
        storage=None,
        symbols=cfg.target_symbols,
        config=cfg.dashboard,
        on_select_symbol=lambda sym: app_holder["app"].submit_select_symbol(sym),
        on_manual_refresh=lambda sym: app_holder["app"].submit_manual_refresh(sym),
        on_window_close=lambda: app_holder["app"].request_shutdown("window_closed"),
    )

    app = TradingApp(
        cfg=cfg,
        dashboard=gui,
        enable_llm=not args.no_llm,
        skip_warmup=args.skip_warmup,
    )
    app_holder["app"] = app

    def _backend_thread_entry() -> None:
        try:
            asyncio.run(app.run())
        except Exception as exc:
            logger.exception("Fatal backend error: %s", exc)
            gui.add_event(f"Backend stopped: {exc}", level="ERROR")

    backend_thread = threading.Thread(
        target=_backend_thread_entry,
        name="trading_backend_loop",
        daemon=False,
    )
    backend_thread.start()

    # Handle Ctrl+C / PyCharm Stop cleanly from the main thread.
    def _sig_handler(signum: int, _frame: Any) -> None:
        sig_name = signal.Signals(signum).name
        app.request_shutdown(sig_name)
        gui.request_close()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _sig_handler)
        except (ValueError, OSError):
            pass

    try:
        gui.run_blocking()
    finally:
        app.request_shutdown("gui_exit")
        backend_thread.join(timeout=12.0)


def _run_headless(cfg: AppConfig, args: argparse.Namespace) -> None:
    """Headless mode (`--no-ui`) running asyncio directly on the main thread."""
    _configure_logging(
        log_file=cfg.log_file,
        level_name=args.log_level or cfg.log_level,
        log_to_console=True,
    )
    app = TradingApp(
        cfg=cfg,
        dashboard=None,
        enable_llm=not args.no_llm,
        skip_warmup=args.skip_warmup,
    )

    async def _runner() -> None:
        loop = asyncio.get_running_loop()

        def _handler(signum: int, _frame: Any) -> None:
            loop.call_soon_threadsafe(app.request_shutdown, signal.Signals(signum).name)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass
        await app.run()

    try:
        asyncio.run(_runner())
    except KeyboardInterrupt:
        pass


def main() -> None:
    args = parse_args()
    cfg = load_config(symbols_override=args.symbols)
    if args.no_ui:
        _run_headless(cfg, args)
    else:
        _run_with_gui(cfg, args)


if __name__ == "__main__":
    main()