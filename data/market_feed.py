"""Live 5-minute Alpaca market feed, REST warm-up, and Massive historical backfill."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.live.stock import StockDataStream
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from data.storage import StorageManager

try:
    from massive import RESTClient as MassiveRESTClient
except ImportError:  # Fallback if legacy polygon-api-client is installed
    try:
        from polygon import RESTClient as MassiveRESTClient  # type: ignore
    except ImportError:
        MassiveRESTClient = None  # type: ignore

logger = logging.getLogger(__name__)

BarCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _floor_5m(ts: datetime) -> datetime:
    """Align a UTC timestamp down to its 5-minute candle start (:00, :05, ...)."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)
    return ts.replace(minute=(ts.minute // 5) * 5, second=0, microsecond=0)


@dataclass(slots=True)
class _MinuteSlice:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float]
    trade_count: Optional[int]


@dataclass
class _FiveMinuteBucket:
    symbol: str
    bucket_start: datetime
    slices: dict[datetime, _MinuteSlice] = field(default_factory=dict)

    def add_or_update(self, sl: _MinuteSlice) -> None:
        self.slices[sl.ts] = sl

    def to_bar_dict(self) -> dict[str, Any]:
        ordered = [self.slices[k] for k in sorted(self.slices.keys())]
        first, last = ordered[0], ordered[-1]

        total_vol = sum(s.volume for s in ordered)
        weighted_vwap_num = 0.0
        weighted_vwap_den = 0.0
        for s in ordered:
            if s.vwap is not None and s.volume > 0:
                weighted_vwap_num += s.vwap * s.volume
                weighted_vwap_den += s.volume

        if weighted_vwap_den > 0:
            vwap: Optional[float] = weighted_vwap_num / weighted_vwap_den
        else:
            valid_vwaps = [s.vwap for s in ordered if s.vwap is not None]
            vwap = (
                sum(valid_vwaps) / len(valid_vwaps)
                if valid_vwaps
                else (max(s.high for s in ordered) + min(s.low for s in ordered) + last.close) / 3.0
            )

        counts = [s.trade_count for s in ordered if s.trade_count is not None]
        trade_count = int(sum(counts)) if counts else None

        return {
            "symbol": self.symbol,
            "ts": self.bucket_start,
            "open": float(first.open),
            "high": float(max(s.high for s in ordered)),
            "low": float(min(s.low for s in ordered)),
            "close": float(last.close),
            "volume": float(total_vol),
            "vwap": float(vwap) if vwap is not None else None,
            "trade_count": trade_count,
        }


class FiveMinuteBarAggregator:
    """Resamples 1-minute live bars into aligned 5-minute candles with exact VWAP.

    Stores individual 1-minute slices per bucket so Alpaca `updated_bars` replace
    a specific minute cleanly without double-counting volume.
    """

    def __init__(self, grace_seconds: float = 6.0) -> None:
        self.grace_seconds = float(grace_seconds)
        self._active: dict[str, _FiveMinuteBucket] = {}
        self._recent_closed: dict[str, _FiveMinuteBucket] = {}

    def ingest_minute_bar(
        self,
        symbol: str,
        ts: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        vwap: Optional[float] = None,
        trade_count: Optional[int] = None,
    ) -> list[tuple[dict[str, Any], bool]]:
        """Ingest one 1-minute bar.

        Returns a list of `(bar_dict, is_revision)` tuples to persist:
        - `is_revision=False`: Newly closed 5-minute candle (triggers predictor).
        - `is_revision=True`: Late correction to an already closed candle (DB upsert only).
        """
        sym = symbol.upper()
        bar_ts = (
            ts.replace(tzinfo=timezone.utc)
            if ts.tzinfo is None
            else ts.astimezone(timezone.utc)
        ).replace(second=0, microsecond=0)
        bucket_start = _floor_5m(bar_ts)

        sl = _MinuteSlice(
            ts=bar_ts,
            open=float(open_),
            high=float(high),
            low=float(low),
            close=float(close),
            volume=float(volume),
            vwap=float(vwap) if vwap is not None else None,
            trade_count=int(trade_count) if trade_count is not None else None,
        )

        emitted: list[tuple[dict[str, Any], bool]] = []

        # Handle late updated_bar arriving for the immediately preceding closed bucket.
        recent = self._recent_closed.get(sym)
        if recent is not None and bucket_start == recent.bucket_start:
            recent.add_or_update(sl)
            emitted.append((recent.to_bar_dict(), True))
            return emitted
        if recent is not None and bucket_start < recent.bucket_start:
            # Older stale bar; ignore to avoid out-of-order corruption.
            return emitted

        active = self._active.get(sym)
        if active is not None and bucket_start > active.bucket_start:
            # New 5-minute interval started; flush the previous open bucket.
            emitted.append((active.to_bar_dict(), False))
            self._recent_closed[sym] = active
            active = None
            del self._active[sym]

        if active is None:
            active = _FiveMinuteBucket(symbol=sym, bucket_start=bucket_start)
            self._active[sym] = active

        active.add_or_update(sl)

        # Minute :04, :09, :14, ... is the final minute of the 5-minute candle
        # (Alpaca publishes the 10:04 bar right after 10:05:00 UTC).
        if bar_ts.minute % 5 == 4:
            emitted.append((active.to_bar_dict(), False))
            self._recent_closed[sym] = active
            del self._active[sym]

        return emitted

    def flush_expired(self, now_utc: Optional[datetime] = None) -> list[dict[str, Any]]:
        """Close buckets whose 5-minute window ended > `grace_seconds` ago."""
        now = now_utc or _utc_now()
        flushed: list[dict[str, Any]] = []
        expired_syms: list[str] = []

        for sym, bucket in self._active.items():
            bucket_end = bucket.bucket_start + timedelta(minutes=5)
            if now >= bucket_end + timedelta(seconds=self.grace_seconds):
                flushed.append(bucket.to_bar_dict())
                self._recent_closed[sym] = bucket
                expired_syms.append(sym)

        for sym in expired_syms:
            del self._active[sym]

        return flushed


class MarketFeedManager:
    """Coordinates live Alpaca streaming, REST warm-up, and Massive 5m backfills."""

    def __init__(
        self,
        storage: StorageManager,
        symbols: list[str],
        alpaca_api_key: str,
        alpaca_secret_key: str,
        massive_api_key: Optional[str] = None,
        alpaca_feed: DataFeed = DataFeed.IEX,
        on_bar_close: Optional[BarCallback] = None,
        grace_seconds: float = 6.0,
    ) -> None:
        self.storage = storage
        self.symbols = sorted({s.upper() for s in symbols})
        self.alpaca_api_key = alpaca_api_key
        self.alpaca_secret_key = alpaca_secret_key
        self.massive_api_key = massive_api_key
        self.alpaca_feed = alpaca_feed
        self.on_bar_close = on_bar_close

        self.aggregator = FiveMinuteBarAggregator(grace_seconds=grace_seconds)
        self._hist_client = StockHistoricalDataClient(
            api_key=self.alpaca_api_key,
            secret_key=self.alpaca_secret_key,
        )
        self._stream: Optional[StockDataStream] = None
        self._stop_event = asyncio.Event()
        self._agg_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # 1. Startup Warm-Up (Alpaca Historical REST -> DuckDB)
    # ------------------------------------------------------------------

    def warmup_recent_bars_alpaca(
        self,
        symbols: Optional[list[str]] = None,
        lookback_days: int = 5,
    ) -> int:
        """Fetch recent 5-minute bars from Alpaca REST to warm up live indicators."""
        target_symbols = sorted({s.upper() for s in (symbols or self.symbols)})
        if not target_symbols:
            return 0

        end_dt = _utc_now()
        start_dt = end_dt - timedelta(days=lookback_days)

        request = StockBarsRequest(
            symbol_or_symbols=target_symbols,
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=start_dt,
            end=end_dt,
            feed=self.alpaca_feed,
        )

        logger.info(
            "Warming up %d symbols from Alpaca (%s feed, last %d days)...",
            len(target_symbols),
            self.alpaca_feed.value,
            lookback_days,
        )
        barset = self._hist_client.get_stock_bars(request)
        raw_df = barset.df
        if raw_df is None or raw_df.empty:
            logger.warning("Alpaca warm-up returned 0 bars for %s", target_symbols)
            return 0

        df = raw_df.reset_index().rename(columns={"timestamp": "ts"})
        df["symbol"] = df["symbol"].astype(str).str.upper()
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        written = self.storage.upsert_bars_5m(df)
        logger.info("Alpaca warm-up persisted %d 5-minute bars.", written)
        return written

    # ------------------------------------------------------------------
    # 2. Historical Training Backfill (Massive REST -> DuckDB)
    # ------------------------------------------------------------------

    def backfill_massive_history(
        self,
        symbols: Optional[list[str]] = None,
        start_date: date | str = "",
        end_date: Optional[date | str] = None,
        chunk_days: int = 25,
        calls_per_minute: int = 5,
        max_retries: int = 3,
    ) -> int:
        """Download multi-month/2-year 5m bars from Massive Basic tier safely.

        Chunks date windows so each single `get_aggs` call stays well below the
        50,000 base-aggregate cap and enforces rate-limit pacing between requests.
        """
        if MassiveRESTClient is None:
            raise ImportError(
                "Massive client not installed. Run: pip install -U massive"
            )
        if not self.massive_api_key:
            raise ValueError("MASSIVE_API_KEY is required for Massive historical backfill.")

        target_symbols = sorted({s.upper() for s in (symbols or self.symbols)})
        end_d = (
            date.fromisoformat(end_date)
            if isinstance(end_date, str)
            else (end_date or _utc_now().date())
        )
        if not start_date:
            start_d = end_d - timedelta(days=365)
        elif isinstance(start_date, str):
            start_d = date.fromisoformat(start_date)
        else:
            start_d = start_date

        client = MassiveRESTClient(api_key=self.massive_api_key)
        min_interval = (60.0 / max(1, calls_per_minute)) + 0.5
        last_call_mono = 0.0
        total_written = 0

        for sym in target_symbols:
            cursor = start_d
            sym_written = 0
            logger.info(
                "Starting Massive 5m backfill for %s (%s -> %s, %d-day chunks)",
                sym,
                start_d.isoformat(),
                end_d.isoformat(),
                chunk_days,
            )

            while cursor <= end_d:
                chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)

                # Pace requests strictly within Massive Basic rate limit (5/min).
                elapsed = time.monotonic() - last_call_mono
                if last_call_mono > 0 and elapsed < min_interval:
                    time.sleep(min_interval - elapsed)

                aggs = self._fetch_massive_chunk_with_retry(
                    client=client,
                    symbol=sym,
                    from_str=cursor.isoformat(),
                    to_str=chunk_end.isoformat(),
                    max_retries=max_retries,
                    base_backoff=min_interval,
                )
                last_call_mono = time.monotonic()

                if aggs:
                    rows = [
                        {
                            "symbol": sym,
                            "ts": pd.to_datetime(a.timestamp, unit="ms", utc=True),
                            "open": float(a.open),
                            "high": float(a.high),
                            "low": float(a.low),
                            "close": float(a.close),
                            "volume": float(a.volume),
                            "vwap": float(a.vwap) if getattr(a, "vwap", None) is not None else None,
                            "trade_count": (
                                int(a.transactions)
                                if getattr(a, "transactions", None) is not None
                                else None
                            ),
                        }
                        for a in aggs
                    ]
                    df = pd.DataFrame(rows)
                    written = self.storage.upsert_bars_5m(df)
                    sym_written += written
                    total_written += written
                    logger.info(
                        "Massive %s [%s..%s]: persisted %d bars",
                        sym,
                        cursor.isoformat(),
                        chunk_end.isoformat(),
                        written,
                    )
                else:
                    logger.debug(
                        "Massive %s [%s..%s]: 0 bars returned",
                        sym,
                        cursor.isoformat(),
                        chunk_end.isoformat(),
                    )

                cursor = chunk_end + timedelta(days=1)

            logger.info("Finished Massive backfill for %s (%d bars total).", sym, sym_written)

        return total_written

    @staticmethod
    def _fetch_massive_chunk_with_retry(
        client: Any,
        symbol: str,
        from_str: str,
        to_str: str,
        max_retries: int,
        base_backoff: float,
    ) -> list[Any]:
        for attempt in range(1, max_retries + 1):
            try:
                res = client.get_aggs(
                    ticker=symbol,
                    multiplier=5,
                    timespan="minute",
                    from_=from_str,
                    to=to_str,
                    adjusted=True,
                    sort="asc",
                    limit=50000,
                )
                return list(res) if res else []
            except Exception as exc:
                if attempt == max_retries:
                    logger.error(
                        "Massive chunk failed permanently for %s [%s..%s]: %s",
                        symbol,
                        from_str,
                        to_str,
                        exc,
                    )
                    raise
                sleep_s = base_backoff * attempt
                logger.warning(
                    "Massive request error for %s [%s..%s] (attempt %d/%d): %s — retrying in %.1fs",
                    symbol,
                    from_str,
                    to_str,
                    attempt,
                    max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
        return []

    # ------------------------------------------------------------------
    # 3. Live WebSocket Stream + 5-Minute Candle Emitter (Asyncio)
    # ------------------------------------------------------------------

    async def start_live_stream(self, reconnect_delay: float = 5.0) -> None:
        """Run Alpaca WebSocket stream + expiration watchdog inside caller's loop."""
        self._stop_event.clear()
        watchdog_task = asyncio.create_task(
            self._watchdog_loop(), name="market_feed_watchdog"
        )

        try:
            attempt = 0
            while not self._stop_event.is_set():
                attempt += 1
                self._stream = StockDataStream(
                    api_key=self.alpaca_api_key,
                    secret_key=self.alpaca_secret_key,
                    feed=self.alpaca_feed,
                )
                self._stream.subscribe_bars(self._handle_minute_bar, *self.symbols)
                self._stream.subscribe_updated_bars(
                    self._handle_minute_bar, *self.symbols
                )

                logger.info(
                    "Connecting Alpaca StockDataStream (%s) for %s (attempt %d)...",
                    self.alpaca_feed.value,
                    ", ".join(self.symbols),
                    attempt,
                )
                try:
                    # Await internal coroutine directly to avoid nested asyncio.run() error.
                    await self._stream._run_forever()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    wait_s = min(reconnect_delay * attempt, 60.0)
                    logger.warning(
                        "Alpaca WebSocket disconnected (%s). Reconnecting in %.1fs...",
                        exc,
                        wait_s,
                    )
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        pass
                else:
                    # Clean exit from _run_forever (e.g., after stop_live_stream).
                    if self._stop_event.is_set():
                        break
                    await asyncio.sleep(reconnect_delay)
        finally:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass
            await self._close_stream()

    async def stop_live_stream(self) -> None:
        """Signal graceful shutdown of WebSocket stream and watchdog."""
        self._stop_event.set()
        await self._close_stream()

    async def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                await self._stream.stop_ws()
            except Exception:
                pass
            try:
                await self._stream.close()
            except Exception:
                pass
            self._stream = None

    async def _handle_minute_bar(self, bar: Any) -> None:
        """Async callback invoked by Alpaca StockDataStream on every 1-minute bar."""
        async with self._agg_lock:
            emitted = self.aggregator.ingest_minute_bar(
                symbol=bar.symbol,
                ts=bar.timestamp,
                open_=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                volume=bar.volume,
                vwap=getattr(bar, "vwap", None),
                trade_count=getattr(bar, "trade_count", None),
            )

        for bar_dict, is_revision in emitted:
            await self._persist_and_notify(bar_dict, is_revision=is_revision)

    async def _watchdog_loop(self) -> None:
        """Flush any quiet 5-minute buckets whose final minute had zero trades."""
        while not self._stop_event.is_set():
            await asyncio.sleep(2.0)
            async with self._agg_lock:
                expired = self.aggregator.flush_expired(_utc_now())
            for bar_dict in expired:
                await self._persist_and_notify(bar_dict, is_revision=False)

    async def _persist_and_notify(
        self,
        bar_dict: dict[str, Any],
        is_revision: bool,
    ) -> None:
        df = pd.DataFrame([bar_dict])
        await asyncio.to_thread(self.storage.upsert_bars_5m, df)

        if is_revision:
            logger.debug(
                "Updated closed 5m bar for %s @ %s",
                bar_dict["symbol"],
                bar_dict["ts"].isoformat(),
            )
            return

        logger.info(
            "Closed 5m bar | %s @ %s | O=%.2f H=%.2f L=%.2f C=%.2f V=%.0f VWAP=%s",
            bar_dict["symbol"],
            bar_dict["ts"].strftime("%H:%M UTC"),
            bar_dict["open"],
            bar_dict["high"],
            bar_dict["low"],
            bar_dict["close"],
            bar_dict["volume"],
            f"{bar_dict['vwap']:.2f}" if bar_dict["vwap"] is not None else "N/A",
        )

        if self.on_bar_close is not None:
            try:
                result = self.on_bar_close(bar_dict["symbol"], bar_dict)
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                logger.exception(
                    "on_bar_close callback failed for %s: %s",
                    bar_dict["symbol"],
                    exc,
                )


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO)
    load_dotenv()

    # 1. Offline deterministic test of FiveMinuteBarAggregator math
    agg = FiveMinuteBarAggregator(grace_seconds=6.0)
    base_ts = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)
    emitted_all = []
    for i in range(5):
        emitted_all.extend(
            agg.ingest_minute_bar(
                symbol="NVDA",
                ts=base_ts + timedelta(minutes=i),
                open_=140.0 + i * 0.1,
                high=140.2 + i * 0.1,
                low=139.9 + i * 0.1,
                close=140.1 + i * 0.1,
                volume=1000 * (i + 1),
                vwap=140.05 + i * 0.1,
                trade_count=50 + i,
            )
        )
    print("Offline 5m aggregated bar:", emitted_all)

    # 2. Optional live Alpaca warm-up test if keys are present in .env
    alpaca_key = os.getenv("ALPACA_API_KEY")
    alpaca_secret = os.getenv("ALPACA_SECRET_KEY")
    if alpaca_key and alpaca_secret:
        with StorageManager(
            duckdb_path="data/store_smoke_test/test.duckdb",
            lancedb_dir="data/store_smoke_test/test_lancedb",
            embedding_dim=4,
        ) as store:
            feed = MarketFeedManager(
                storage=store,
                symbols=["NVDA", "SPY", "QQQ"],
                alpaca_api_key=alpaca_key,
                alpaca_secret_key=alpaca_secret,
                massive_api_key=os.getenv("MASSIVE_API_KEY"),
            )
            feed.warmup_recent_bars_alpaca(lookback_days=3)
            print(store.get_recent_bars("NVDA", limit=5))
    else:
        print("Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env to run live warm-up.")