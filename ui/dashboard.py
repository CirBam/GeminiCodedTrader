"""Non-blocking Rich terminal dashboard for live 5-minute stock intelligence."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from data.storage import StorageManager
from engines.sentiment_scorer import SentimentScorer, compute_decayed_sentiment_features

logger = logging.getLogger(__name__)

try:
    ET_ZONE: timezone | ZoneInfo = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:
    ET_ZONE = timezone(timedelta(hours=-5))


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(ts: Any) -> Optional[datetime]:
    if ts is None:
        return None
    if isinstance(ts, pd.Timestamp):
        if pd.isna(ts):
            return None
        dt = ts.to_pydatetime()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except Exception:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fmt_et(ts: Any, include_seconds: bool = False) -> str:
    dt = _ensure_utc(ts)
    if dt is None:
        return "--:--"
    fmt = "%H:%M:%S ET" if include_seconds else "%H:%M ET"
    return dt.astimezone(ET_ZONE).strftime(fmt)


def _fmt_age(ts: Any, now: Optional[datetime] = None) -> str:
    dt = _ensure_utc(ts)
    if dt is None:
        return "n/a"
    ref = now or _utc_now()
    secs = max(0.0, (ref - dt).total_seconds())
    if secs < 60:
        return f"{int(secs)}s ago"
    if secs < 3600:
        return f"{int(secs // 60)}m ago"
    return f"{secs / 3600.0:.1f}h ago"


def _prob_bar(prob: float, width: int = 20, style: str = "green") -> Text:
    clamped = max(0.0, min(1.0, float(prob)))
    filled = int(round(clamped * width))
    empty = max(0, width - filled)
    txt = Text()
    txt.append("█" * filled, style=style)
    txt.append("░" * empty, style="dim white")
    txt.append(f" {clamped * 100.0:5.1f}%", style=f"bold {style}")
    return txt


def _bias_meter(bias: float, width: int = 20) -> Text:
    """Render a centered -1.0 .. +1.0 gauge for Loop 1 macro_bias."""
    clamped = max(-1.0, min(1.0, float(bias)))
    half = width // 2
    filled = int(round(abs(clamped) * half))

    txt = Text()
    if clamped < 0:
        txt.append("░" * (half - filled), style="dim white")
        txt.append("█" * filled, style="bold red")
        txt.append("│", style="bold white")
        txt.append("░" * half, style="dim white")
        color = "red"
    elif clamped > 0:
        txt.append("░" * half, style="dim white")
        txt.append("│", style="bold white")
        txt.append("█" * filled, style="bold green")
        txt.append("░" * (half - filled), style="dim white")
        color = "green"
    else:
        txt.append("░" * half, style="dim white")
        txt.append("│", style="bold white")
        txt.append("░" * half, style="dim white")
        color = "yellow"

    txt.append(f" {clamped:+.2f}", style=f"bold {color}")
    return txt


@dataclass(slots=True)
class DashboardConfig:
    """Refresh cadence, display density, and PyCharm console rendering options."""

    refresh_per_second: float = 1.5
    storage_sync_seconds: float = 2.0
    history_rows: int = 7
    headline_rows: int = 6
    log_buffer_size: int = 5
    # False works more reliably inside PyCharm's emulated output console on Windows.
    use_alt_screen: bool = False
    intercept_root_logs: bool = True


@dataclass
class _SymbolSnapshot:
    symbol: str
    latest_bar: Optional[dict[str, Any]] = None
    prev_close: Optional[float] = None
    session_open: Optional[float] = None
    latest_prediction: Optional[dict[str, Any]] = None
    recent_predictions: list[dict[str, Any]] = field(default_factory=list)
    sentiment_features: dict[str, float] = field(default_factory=dict)
    recent_headlines: list[dict[str, Any]] = field(default_factory=list)
    social_summary: list[dict[str, Any]] = field(default_factory=list)
    dossier: Optional[dict[str, Any]] = None
    last_shock: Optional[dict[str, Any]] = None


class DashboardLogHandler(logging.Handler):
    """Captures Python log records cleanly into the Rich footer ring buffer."""

    def __init__(self, target_deque: deque[tuple[str, str, str]], lock: threading.Lock) -> None:
        super().__init__(level=logging.INFO)
        self._buf = target_deque
        self._lock = lock

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts_str = datetime.fromtimestamp(record.created, tz=timezone.utc).astimezone(
                ET_ZONE
            ).strftime("%H:%M:%S")
            msg = record.getMessage()
            # Keep single-line concise entries for the footer.
            msg = " ".join(msg.split())[:130]
            with self._lock:
                self._buf.append((ts_str, record.levelname, msg))
        except Exception:
            pass


class LiveDashboard:
    """Asyncio-friendly Rich terminal dashboard wired to StorageManager & engines."""

    def __init__(
        self,
        storage: StorageManager,
        symbols: Sequence[str],
        config: Optional[DashboardConfig] = None,
        sentiment_scorer: Optional[SentimentScorer] = None,
    ) -> None:
        self.storage = storage
        self.symbols = sorted({s.upper() for s in symbols})
        if not self.symbols:
            raise ValueError("LiveDashboard requires at least one target symbol.")

        self.config = config or DashboardConfig()
        self.sentiment_scorer = sentiment_scorer
        self.active_symbol = self.symbols[0]

        self._lock = threading.Lock()
        self._stop_event = asyncio.Event()
        self._started_at = _utc_now()
        self._snapshots: dict[str, _SymbolSnapshot] = {
            sym: _SymbolSnapshot(symbol=sym) for sym in self.symbols
        }
        self._log_lines: deque[tuple[str, str, str]] = deque(
            maxlen=self.config.log_buffer_size
        )
        self._status_flags: dict[str, str] = {
            "Market": "INIT",
            "News": "INIT",
            "LLM": "IDLE",
            "Predictor": "READY",
        }
        self._log_handler = DashboardLogHandler(self._log_lines, self._lock)
        self._detached_handlers: list[logging.Handler] = []
        self._console = Console(force_terminal=True)

    # ------------------------------------------------------------------
    # 1. Push Callbacks (Wired into MarketFeed, Sentiment, Dossier, Predictor)
    # ------------------------------------------------------------------

    def set_status(self, component: str, state: str) -> None:
        with self._lock:
            self._status_flags[component] = state

    def add_event(self, message: str, level: str = "INFO") -> None:
        ts_str = _utc_now().astimezone(ET_ZONE).strftime("%H:%M:%S")
        with self._lock:
            self._log_lines.append((ts_str, level.upper(), message[:130]))

    def on_bar_close(self, symbol: str, bar_dict: dict[str, Any]) -> None:
        sym = symbol.upper()
        with self._lock:
            snap = self._snapshots.get(sym)
            if snap is None:
                return
            if snap.latest_bar is not None:
                snap.prev_close = float(snap.latest_bar["close"])
            snap.latest_bar = dict(bar_dict)
            self._status_flags["Market"] = "LIVE"

    def on_prediction(self, symbol: str, prediction: dict[str, Any]) -> None:
        sym = symbol.upper()
        with self._lock:
            snap = self._snapshots.get(sym)
            if snap is None:
                return
            snap.latest_prediction = dict(prediction)
            # Focus multi-ticker dashboard on any HIGH-confidence alert automatically.
            if prediction.get("confidence_tier") == "HIGH":
                self.active_symbol = sym
            self._status_flags["Predictor"] = f"OK ({prediction.get('latency_ms', 0):.0f}ms)"

    def on_dossier_updated(self, symbol: str, snapshot: dict[str, Any]) -> None:
        sym = symbol.upper()
        with self._lock:
            snap = self._snapshots.get(sym)
            if snap is None:
                return
            snap.dossier = dict(snapshot)
            self._status_flags["LLM"] = f"OK ({snapshot.get('elapsed_seconds', 0):.1f}s)"

    def on_sentiment_shock(self, symbol: str, shock_payload: dict[str, Any]) -> None:
        sym = symbol.upper()
        with self._lock:
            snap = self._snapshots.get(sym)
            if snap is None:
                return
            snap.last_shock = dict(shock_payload)
            self.active_symbol = sym
            self._status_flags["News"] = "SHOCK"

    # ------------------------------------------------------------------
    # 2. Periodic DuckDB State Pull (Runs via asyncio.to_thread)
    # ------------------------------------------------------------------

    def _sync_from_storage_sync(self) -> None:
        now = _utc_now()
        for sym in self.symbols:
            bars = self.storage.get_recent_bars(sym, limit=78)
            preds_df = self.storage.get_recent_predictions(sym, limit=self.config.history_rows)
            sent_df = self.storage.get_sentiment_window(sym, as_of=now, lookback_minutes=960)
            social_df = self.storage.get_latest_social_metrics(sym, as_of=now, lookback_hours=24)
            dossier = self.storage.get_latest_dossier(sym, as_of=now)

            if self.sentiment_scorer is not None:
                sent_feats = self.sentiment_scorer.get_live_sentiment_features(sym, as_of=now)
            else:
                sent_feats = compute_decayed_sentiment_features(sent_df, as_of=now)

            latest_bar: Optional[dict[str, Any]] = None
            prev_close: Optional[float] = None
            session_open: Optional[float] = None
            if not bars.empty:
                latest_bar = bars.iloc[-1].to_dict()
                session_open = float(bars.iloc[0]["open"])
                if len(bars) >= 2:
                    prev_close = float(bars.iloc[-2]["close"])

            recent_preds = preds_df.to_dict(orient="records") if not preds_df.empty else []

            recent_headlines: list[dict[str, Any]] = []
            if not sent_df.empty:
                tail = sent_df.tail(self.config.headline_rows).iloc[::-1]
                recent_headlines = tail.to_dict(orient="records")

            social_summary: list[dict[str, Any]] = []
            if not social_df.empty:
                latest_social = social_df.groupby("source", as_index=False).last()
                social_summary = latest_social.to_dict(orient="records")

            with self._lock:
                snap = self._snapshots[sym]
                if latest_bar is not None:
                    snap.latest_bar = latest_bar
                    snap.prev_close = prev_close
                    snap.session_open = session_open
                if recent_preds:
                    snap.recent_predictions = recent_preds
                    if snap.latest_prediction is None:
                        snap.latest_prediction = recent_preds[0]
                snap.sentiment_features = sent_feats
                snap.recent_headlines = recent_headlines
                snap.social_summary = social_summary
                if dossier is not None:
                    snap.dossier = dossier

    # ------------------------------------------------------------------
    # 3. Rich Layout & Panel Builders
    # ------------------------------------------------------------------

    def _build_header(self, snap: _SymbolSnapshot, now: datetime) -> Panel:
        uptime_mins = int((now - self._started_at).total_seconds() // 60)
        et_clock = now.astimezone(ET_ZONE).strftime("%Y-%m-%d %H:%M:%S ET")

        title_line = Text()
        title_line.append(" LOCAL 5M QUANT + RAG TERMINAL ", style="bold black on bright_cyan")
        title_line.append(f"  Focus: ", style="dim")
        title_line.append(f"{snap.symbol}", style="bold bright_white")

        if len(self.symbols) > 1:
            others = [s for s in self.symbols if s != snap.symbol]
            title_line.append(f"  (Watchlist: {', '.join(others)})", style="dim")

        title_line.append("   │   ", style="dim")
        for comp, state in self._status_flags.items():
            color = "green" if any(k in state for k in ("LIVE", "OK", "READY")) else (
                "bold magenta" if "SHOCK" in state else "yellow"
            )
            title_line.append(f"{comp}:", style="dim")
            title_line.append(f"{state} ", style=color)

        title_line.append(f"  │  {et_clock}  (up {uptime_mins}m)", style="cyan")
        return Panel(title_line, box=box.ROUNDED, border_style="bright_cyan", padding=(0, 1))

    def _build_prediction_panel(self, snap: _SymbolSnapshot, now: datetime) -> Panel:
        pred = snap.latest_prediction
        if pred is None:
            body = Text(
                "Waiting for first 5-minute bar close and trained model prediction...\n"
                "Run `pipeline/train_model.py` if no model artifact exists in `models/`.",
                style="dim italic",
            )
            return Panel(
                body,
                title=f"[bold]5-Minute Direction Signal ({snap.symbol})[/bold]",
                border_style="blue",
                box=box.ROUNDED,
            )

        cls = str(pred.get("predicted_class", "FLAT")).upper()
        tier = str(pred.get("confidence_tier", "LOW")).upper()
        p_up = float(pred.get("p_up", 0.0))
        p_flat = float(pred.get("p_flat", 0.0))
        p_down = float(pred.get("p_down", 0.0))

        cls_style = {
            "UP": "bold black on bright_green",
            "DOWN": "bold white on red",
            "FLAT": "bold black on yellow",
        }.get(cls, "bold white on blue")

        tier_style = {
            "HIGH": "bold bright_green",
            "MODERATE": "bold cyan",
            "LOW": "dim yellow",
        }.get(tier, "white")

        border_color = (
            "bright_green" if (cls == "UP" and tier != "LOW") else (
                "red" if (cls == "DOWN" and tier != "LOW") else "yellow"
            )
        )

        banner = Text()
        banner.append(f"  {cls}  ", style=cls_style)
        banner.append("   Confidence: ", style="dim")
        tier_label = f"{tier} (NO-TRADE ZONE)" if tier == "LOW" else tier
        banner.append(tier_label, style=tier_style)
        banner.append(
            f"   │   Bar: {_fmt_et(pred.get('bar_ts'))} ({_fmt_age(pred.get('predicted_at'), now)})",
            style="dim",
        )

        prob_tbl = Table.grid(padding=(0, 1))
        prob_tbl.add_column(width=8)
        prob_tbl.add_column()
        prob_tbl.add_row(Text("P(UP)", style="bold green"), _prob_bar(p_up, width=22, style="green"))
        prob_tbl.add_row(Text("P(FLAT)", style="bold yellow"), _prob_bar(p_flat, width=22, style="yellow"))
        prob_tbl.add_row(Text("P(DOWN)", style="bold red"), _prob_bar(p_down, width=22, style="red"))

        meta = Text()
        meta.append("Top Drivers: ", style="bold white")
        meta.append(str(pred.get("top_driver") or "n/a"), style="bright_cyan")
        meta.append(f"\nModel: ", style="dim")
        meta.append(str(pred.get("model_version") or "unknown"), style="dim white")
        if pred.get("latency_ms") is not None:
            meta.append(f"  │  Inference: {float(pred['latency_ms']):.1f} ms", style="dim")

        return Panel(
            Group(banner, Text(""), prob_tbl, Text(""), meta),
            title=f"[bold]5-Minute Direction Signal ({snap.symbol})[/bold]",
            border_style=border_color,
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _build_market_and_sentiment_panel(self, snap: _SymbolSnapshot) -> Panel:
        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)

        # Left sub-table: Intraday 5m Price & VWAP
        mkt_tbl = Table(box=None, show_header=False, padding=(0, 1))
        mkt_tbl.add_column(style="dim", width=15)
        mkt_tbl.add_column(justify="right")

        bar = snap.latest_bar
        if bar is not None:
            close_px = float(bar["close"])
            open_px = float(bar["open"])
            high_px = float(bar["high"])
            low_px = float(bar["low"])
            vol = float(bar["volume"])
            vwap_raw = bar.get("vwap")
            vwap = float(vwap_raw) if vwap_raw is not None and pd.notna(vwap_raw) else None

            ref_prev = snap.prev_close if snap.prev_close and snap.prev_close > 0 else open_px
            chg_pct = ((close_px - ref_prev) / ref_prev * 100.0) if ref_prev > 0 else 0.0
            chg_style = "bold green" if chg_pct >= 0 else "bold red"

            mkt_tbl.add_row("Last Close", Text(f"${close_px:,.2f} ({chg_pct:+.2f}%)", style=chg_style))
            mkt_tbl.add_row("5m Range", f"${low_px:,.2f} - ${high_px:,.2f}")
            if vwap and vwap > 0:
                vwap_diff = (close_px - vwap) / vwap * 100.0
                v_style = "green" if vwap_diff >= 0 else "red"
                mkt_tbl.add_row("Bar VWAP", Text(f"${vwap:,.2f} ({vwap_diff:+.2f}%)", style=v_style))
            else:
                mkt_tbl.add_row("Bar VWAP", "n/a")
            mkt_tbl.add_row("5m Volume", f"{vol:,.0f}")
            mkt_tbl.add_row("Bar Timestamp", _fmt_et(bar.get("ts")))
        else:
            mkt_tbl.add_row("Market Feed", Text("No 5m bars yet", style="dim italic"))

        # Right sub-table: Decayed Sentiment Velocity & Social Attention
        sf = snap.sentiment_features
        sent_tbl = Table(box=None, show_header=False, padding=(0, 1))
        sent_tbl.add_column(style="dim", width=17)
        sent_tbl.add_column(justify="right")

        def _pol_txt(val: float) -> Text:
            style = "bold green" if val > 0.12 else ("bold red" if val < -0.12 else "yellow")
            return Text(f"{val:+.3f}", style=style)

        d15 = float(sf.get("sent_decay_15m", 0.0))
        d60 = float(sf.get("sent_decay_60m", 0.0))
        d240 = float(sf.get("sent_decay_240m", 0.0))
        vel = float(sf.get("sent_velocity_short_mid", 0.0))
        vol_z = float(sf.get("news_volume_zscore", 0.0))
        news_cnt = int(sf.get("news_count_window", 0.0))

        sent_tbl.add_row("Sent 15m / 60m", Text.assemble(_pol_txt(d15), " / ", _pol_txt(d60)))
        sent_tbl.add_row("Sent 240m", _pol_txt(d240))
        sent_tbl.add_row("Velocity (15-60)", _pol_txt(vel))
        z_style = "bold magenta" if vol_z >= 2.0 else "white"
        sent_tbl.add_row("News Vol (1h)", Text(f"{news_cnt} (z={vol_z:+.2f})", style=z_style))

        if snap.social_summary:
            soc = snap.social_summary[0]
            rank_val = soc.get("rank")
            rank_str = f" (#{int(rank_val)})" if rank_val is not None and pd.notna(rank_val) else ""
            sent_tbl.add_row("Reddit Mentions", f"{int(soc.get('mentions', 0))}{rank_str}")
        else:
            sent_tbl.add_row("Reddit Mentions", "n/a")

        grid.add_row(mkt_tbl, sent_tbl)
        return Panel(
            grid,
            title="[bold]Intraday Market & Sentiment Velocity[/bold]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _build_history_panel(self, snap: _SymbolSnapshot) -> Panel:
        tbl = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1))
        tbl.add_column("Bar ET", width=9, style="dim")
        tbl.add_column("Call", width=6)
        tbl.add_column("Tier", width=9)
        tbl.add_column("Up / Flat / Down", width=19, justify="center")
        tbl.add_column("Top Driver", overflow="ellipsis", no_wrap=True)

        if not snap.recent_predictions:
            tbl.add_row("--:--", "WAIT", "--", "-- / -- / --", "No historical predictions yet")
        else:
            for row in snap.recent_predictions[: self.config.history_rows]:
                cls = str(row.get("predicted_class", "FLAT")).upper()
                tier = str(row.get("confidence_tier", "LOW")).upper()
                c_style = "bold green" if cls == "UP" else ("bold red" if cls == "DOWN" else "yellow")
                t_style = "bold green" if tier == "HIGH" else ("cyan" if tier == "MODERATE" else "dim")

                probs_str = (
                    f"{float(row.get('p_up', 0))*100:4.1f}%/"
                    f"{float(row.get('p_flat', 0))*100:4.1f}%/"
                    f"{float(row.get('p_down', 0))*100:4.1f}%"
                )
                tbl.add_row(
                    _fmt_et(row.get("bar_ts")),
                    Text(cls, style=c_style),
                    Text(tier, style=t_style),
                    probs_str,
                    str(row.get("top_driver") or "n/a"),
                )

        return Panel(
            tbl,
            title="[bold]Recent 5-Minute Forecasts[/bold]",
            border_style="blue",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _build_dossier_panel(self, snap: _SymbolSnapshot, now: datetime) -> Panel:
        dossier = snap.dossier
        if dossier is None:
            return Panel(
                Text(
                    "Loop 1 LLM briefing pending...\n"
                    "Indexing SEC filings/news into LanceDB and querying Ollama.",
                    style="dim italic",
                ),
                title="[bold]Loop 1 Company Dossier (LLM)[/bold]",
                border_style="magenta",
                box=box.ROUNDED,
            )

        bias = float(dossier.get("macro_bias", 0.0))
        model_name = str(dossier.get("model_name", "ollama"))
        age_str = _fmt_age(dossier.get("generated_at"), now)

        header = Text()
        header.append("Macro Bias: ", style="bold white")
        header.append_text(_bias_meter(bias, width=20))
        header.append(f"   │   {model_name} ({age_str})", style="dim")

        summary_txt = Text(str(dossier.get("summary_md", "")).strip(), style="white")

        bullets = Text()
        catalysts = dossier.get("catalysts") or []
        if catalysts:
            bullets.append("\nActive Catalysts:\n", style="bold green")
            for c in catalysts[:4]:
                bullets.append(f"  + {c}\n", style="green")

        risks = dossier.get("risks") or []
        if risks:
            bullets.append("\nKey Risks:\n", style="bold red")
            for r in risks[:4]:
                bullets.append(f"  - {r}\n", style="red")

        return Panel(
            Group(header, Text(""), summary_txt, bullets),
            title=f"[bold]Loop 1 Company Dossier ({snap.symbol})[/bold]",
            border_style="magenta",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _build_headlines_panel(self, snap: _SymbolSnapshot, now: datetime) -> Panel:
        blocks: list[Any] = []

        if snap.last_shock is not None:
            sh = snap.last_shock
            shock_txt = Text()
            shock_txt.append(" SHOCK ALERT ", style="bold white on magenta")
            shock_txt.append(
                f" ({_fmt_age(sh.get('triggered_at'), now)} | "
                f"pol={float(sh.get('polarity', 0.0)):+.2f} | "
                f"z={float(sh.get('news_volume_zscore', 0.0)):+.2f}) ",
                style="bold magenta",
            )
            shock_txt.append(str(sh.get("headline", ""))[:95], style="bold white")
            blocks.append(shock_txt)

        tbl = Table(box=box.SIMPLE_HEAD, expand=True, padding=(0, 1))
        tbl.add_column("Age", width=8, style="dim")
        tbl.add_column("Pol", width=6, justify="right")
        tbl.add_column("Source", width=14, style="dim", overflow="ellipsis", no_wrap=True)
        tbl.add_column("Headline", overflow="ellipsis", no_wrap=True)

        if not snap.recent_headlines:
            tbl.add_row("--", "--", "--", "No scored headlines recorded in last 16h.")
        else:
            for item in snap.recent_headlines[: self.config.headline_rows]:
                pol = float(item.get("polarity", 0.0))
                p_style = "bold green" if pol > 0.15 else ("bold red" if pol < -0.15 else "yellow")
                src = str(item.get("source", "")).split(":")[-1]
                tbl.add_row(
                    _fmt_age(item.get("published_at"), now),
                    Text(f"{pol:+.2f}", style=p_style),
                    src,
                    str(item.get("headline", "")),
                )

        blocks.append(tbl)
        return Panel(
            Group(*blocks),
            title="[bold]FinSense-ModernBERT Live Headlines[/bold]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def _build_footer(self) -> Panel:
        if not self._log_lines:
            txt = Text("System initialized. Waiting for background feed events...", style="dim")
        else:
            txt = Text()
            for idx, (ts_str, lvl, msg) in enumerate(self._log_lines):
                if idx > 0:
                    txt.append("\n")
                lvl_style = (
                    "bold red" if lvl in ("ERROR", "CRITICAL") else (
                        "yellow" if lvl == "WARNING" else "dim cyan"
                    )
                )
                txt.append(f"{ts_str} ", style="dim")
                txt.append(f"[{lvl:<7}] ", style=lvl_style)
                txt.append(msg, style="white")

        return Panel(
            txt,
            title="[dim]System Log[/dim]",
            border_style="dim white",
            box=box.ROUNDED,
            padding=(0, 1),
        )

    def render(self) -> Layout:
        """Assemble the complete terminal layout from the latest thread-safe state."""
        now = _utc_now()
        with self._lock:
            snap = self._snapshots[self.active_symbol]
            header = self._build_header(snap, now)
            pred_panel = self._build_prediction_panel(snap, now)
            mkt_panel = self._build_market_and_sentiment_panel(snap)
            hist_panel = self._build_history_panel(snap)
            dossier_panel = self._build_dossier_panel(snap, now)
            news_panel = self._build_headlines_panel(snap, now)
            footer = self._build_footer()

        root = Layout(name="root")
        root.split_column(
            Layout(header, name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(footer, name="footer", size=self.config.log_buffer_size + 2),
        )

        root["body"].split_row(
            Layout(name="left", ratio=1),
            Layout(name="right", ratio=1),
        )
        root["left"].split_column(
            Layout(pred_panel, name="prediction", size=11),
            Layout(mkt_panel, name="market", size=8),
            Layout(hist_panel, name="history", ratio=1),
        )
        root["right"].split_column(
            Layout(dossier_panel, name="dossier", ratio=3),
            Layout(news_panel, name="headlines", ratio=2),
        )
        return root

    # ------------------------------------------------------------------
    # 4. Async Lifecycle (Runs Concurrently Inside `main.py`)
    # ------------------------------------------------------------------

    def _attach_log_interceptor(self) -> None:
        if not self.config.intercept_root_logs:
            return
        root_logger = logging.getLogger()
        self._detached_handlers = [
            h for h in root_logger.handlers if isinstance(h, logging.StreamHandler)
        ]
        for h in self._detached_handlers:
            root_logger.removeHandler(h)
        root_logger.addHandler(self._log_handler)

    def _detach_log_interceptor(self) -> None:
        if not self.config.intercept_root_logs:
            return
        root_logger = logging.getLogger()
        root_logger.removeHandler(self._log_handler)
        for h in self._detached_handlers:
            root_logger.addHandler(h)
        self._detached_handlers.clear()

    async def start(self) -> None:
        """Start the live terminal render loop and background DuckDB sync loop."""
        self._stop_event.clear()
        self._attach_log_interceptor()

        # Perform one initial sync before opening the Live frame.
        try:
            await asyncio.to_thread(self._sync_from_storage_sync)
        except Exception as exc:
            self.add_event(f"Initial storage sync warning: {exc}", level="WARNING")

        sync_task = asyncio.create_task(self._storage_sync_loop(), name="dashboard_sync")
        refresh_delay = 1.0 / max(0.5, float(self.config.refresh_per_second))

        try:
            with Live(
                self.render(),
                console=self._console,
                refresh_per_second=self.config.refresh_per_second,
                screen=self.config.use_alt_screen,
                transient=False,
            ) as live:
                while not self._stop_event.is_set():
                    live.update(self.render())
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=refresh_delay)
                        break
                    except asyncio.TimeoutError:
                        continue
        except asyncio.CancelledError:
            raise
        finally:
            sync_task.cancel()
            try:
                await sync_task
            except asyncio.CancelledError:
                pass
            self._detach_log_interceptor()

    async def _storage_sync_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.config.storage_sync_seconds,
                )
                break
            except asyncio.TimeoutError:
                try:
                    await asyncio.to_thread(self._sync_from_storage_sync)
                except Exception as exc:
                    self.add_event(f"Dashboard sync error: {exc}", level="WARNING")

    async def stop(self) -> None:
        """Stop the live terminal loop and restore normal logging."""
        self._stop_event.set()


# ----------------------------------------------------------------------
# Quick Local Visual Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_dir = Path("data/store_smoke_test")

    async def _demo() -> None:
        with StorageManager(
            duckdb_path=test_dir / "dashboard_test.duckdb",
            lancedb_dir=test_dir / "dashboard_lancedb",
            embedding_dim=4,
        ) as store:
            now = _utc_now().replace(second=0, microsecond=0)
            bars = pd.DataFrame(
                [
                    {
                        "symbol": "NVDA",
                        "ts": now - timedelta(minutes=10),
                        "open": 141.10,
                        "high": 141.60,
                        "low": 140.95,
                        "close": 141.45,
                        "volume": 310_000,
                        "vwap": 141.30,
                        "trade_count": 2150,
                    },
                    {
                        "symbol": "NVDA",
                        "ts": now - timedelta(minutes=5),
                        "open": 141.45,
                        "high": 142.35,
                        "low": 141.40,
                        "close": 142.20,
                        "volume": 485_000,
                        "vwap": 141.88,
                        "trade_count": 3420,
                    },
                ]
            )
            store.upsert_bars_5m(bars)
            store.upsert_sentiment_events(
                [
                    {
                        "event_id": "dash_evt_1",
                        "symbol": "NVDA",
                        "source": "finnhub:reuters",
                        "published_at": now - timedelta(minutes=3),
                        "headline": "Hyperscalers expand Q1 Blackwell rack orders ahead of schedule",
                        "p_pos": 0.91,
                        "p_neg": 0.03,
                        "p_neu": 0.06,
                        "polarity": 0.88,
                    },
                    {
                        "event_id": "dash_evt_2",
                        "symbol": "NVDA",
                        "source": "marketaux:bloomberg",
                        "published_at": now - timedelta(minutes=38),
                        "headline": "Semiconductor ETF leads morning volume on strong data center checks",
                        "p_pos": 0.74,
                        "p_neg": 0.08,
                        "p_neu": 0.18,
                        "polarity": 0.66,
                    },
                ]
            )
            store.upsert_social_metrics(
                [
                    {
                        "symbol": "NVDA",
                        "ts": now - timedelta(minutes=2),
                        "source": "apewisdom_reddit",
                        "mentions": 184,
                        "rank": 2,
                        "upvotes": 1420,
                    }
                ]
            )
            store.save_dossier_snapshot(
                symbol="NVDA",
                macro_bias=0.58,
                summary_md=(
                    "Data-center demand remains the dominant intraday driver following "
                    "fresh hyperscaler order reports. Price is holding above session VWAP "
                    "with expanding relative volume and supportive semiconductor sector breadth."
                ),
                catalysts=[
                    "Accelerated hyperscaler Blackwell rack order confirmations",
                    "Positive relative strength vs. QQQ on 1.6x average volume",
                ],
                risks=[
                    "Ongoing export licensing headline sensitivity",
                    "Extended intraday distance above session VWAP",
                ],
                model_name="qwen3:14b",
                generated_at=now - timedelta(minutes=4),
            )
            store.save_prediction_5m(
                symbol="NVDA",
                bar_ts=now - timedelta(minutes=5),
                p_up=0.635,
                p_flat=0.225,
                p_down=0.140,
                predicted_class="UP",
                confidence_tier="HIGH",
                model_version="nvda_lgbm_5m_demo",
                top_driver="sent_decay_15m (+0.42), session_vwap_dist_pct (+0.29)",
                predicted_at=now,
            )

            dash = LiveDashboard(storage=store, symbols=["NVDA"])
            dash.set_status("Market", "LIVE")
            dash.set_status("LLM", "OK (2.8s)")
            dash.on_sentiment_shock(
                "NVDA",
                {
                    "triggered_at": now - timedelta(minutes=3),
                    "headline": "Hyperscalers expand Q1 Blackwell rack orders ahead of schedule",
                    "polarity": 0.88,
                    "news_volume_zscore": 2.85,
                },
            )
            dash.add_event("Smoke test running — dashboard will exit cleanly in 6 seconds.")

            task = asyncio.create_task(dash.start())
            await asyncio.sleep(6.0)
            await dash.stop()
            await task

    asyncio.run(_demo())