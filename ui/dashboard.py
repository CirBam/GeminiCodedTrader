"""Native CustomTkinter desktop GUI with 5-minute updates and stock selector."""

from __future__ import annotations

import logging
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import customtkinter as ctk
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

try:
    import winsound
except ImportError:
    winsound = None  # type: ignore[assignment]

from data.storage import StorageManager
from engines.sentiment_scorer import SentimentScorer, compute_decayed_sentiment_features

logger = logging.getLogger(__name__)

try:
    ET_ZONE: timezone | ZoneInfo = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:
    ET_ZONE = timezone(timedelta(hours=-5))

# Color palette (clean dark slate theme)
BG_APP = "#0f172a"
BG_CARD = "#1e293b"
BG_ROW = "#263348"
BORDER_SUBTLE = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_AMBER = "#f59e0b"
ACCENT_PURPLE = "#a855f7"

DEFAULT_QUICK_PICKS = ("NVDA", "AAPL", "MSFT", "TSLA", "AMD", "AMZN", "META", "GOOGL")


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


def _next_5m_refresh_utc(
    now: datetime,
    interval_seconds: int = 300,
    bar_buffer_seconds: int = 8,
) -> datetime:
    """Align next UI refresh to the 5-minute clock (+ buffer for bar close & inference)."""
    if interval_seconds == 300:
        floored = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0)
        candidate = floored + timedelta(minutes=5, seconds=bar_buffer_seconds)
        if candidate <= now:
            candidate += timedelta(minutes=5)
        return candidate
    return now + timedelta(seconds=max(10, interval_seconds))


@dataclass(slots=True)
class DashboardConfig:
    """Settings for the desktop GUI (keeps full compatibility with config.py)."""

    refresh_per_second: float = 1.5
    storage_sync_seconds: float = 2.0
    history_rows: int = 10
    headline_rows: int = 10
    log_buffer_size: int = 6
    use_alt_screen: bool = False
    intercept_root_logs: bool = True

    update_interval_seconds: int = 300
    bar_close_buffer_seconds: int = 8
    window_geometry: str = "1320x840"
    quick_pick_symbols: tuple[str, ...] = DEFAULT_QUICK_PICKS


@dataclass
class _SymbolViewData:
    symbol: str
    latest_bar: Optional[dict[str, Any]] = None
    prev_close: Optional[float] = None
    latest_prediction: Optional[dict[str, Any]] = None
    recent_predictions: list[dict[str, Any]] = field(default_factory=list)
    sentiment_features: dict[str, float] = field(default_factory=dict)
    recent_headlines: list[dict[str, Any]] = field(default_factory=list)
    social_summary: list[dict[str, Any]] = field(default_factory=list)
    dossier: Optional[dict[str, Any]] = None
    last_shock: Optional[dict[str, Any]] = None
    accuracy_stats: dict[str, Any] = field(default_factory=dict)
    radar_signals: list[dict[str, Any]] = field(default_factory=list)
    synced_at: Optional[datetime] = None


class DashboardLogHandler(logging.Handler):
    """Forwards recent log messages into the GUI footer bar cleanly."""

    def __init__(self, target_deque: deque[tuple[str, str, str]], lock: threading.Lock) -> None:
        super().__init__(level=logging.INFO)
        self._buf = target_deque
        self._lock = lock

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ts_str = datetime.fromtimestamp(record.created, tz=timezone.utc).astimezone(
                ET_ZONE
            ).strftime("%H:%M:%S")
            msg = " ".join(record.getMessage().split())[:150]
            with self._lock:
                self._buf.append((ts_str, record.levelname, msg))
        except Exception:
            pass


class StockDashboardGUI:
    """Thread-safe native CustomTkinter desktop dashboard.

    Runs on the main thread (`run_blocking()`), while `TradingApp` runs its
    asyncio event loop in a background thread. All external callbacks are
    thread-safe and never touch Tkinter widgets off the main thread.
    """

    def __init__(
        self,
        storage: Optional[StorageManager],
        symbols: Sequence[str],
        config: Optional[DashboardConfig] = None,
        sentiment_scorer: Optional[SentimentScorer] = None,
        on_select_symbol: Optional[Callable[[str], None]] = None,
        on_manual_refresh: Optional[Callable[[str], None]] = None,
        on_window_close: Optional[Callable[[], None]] = None,
        on_retrain: Optional[Callable[[], None]] = None,
    ) -> None:
        self._storage = storage
        self._sentiment_scorer = sentiment_scorer
        self.config = config or DashboardConfig()
        self._on_select_symbol = on_select_symbol
        self._on_manual_refresh = on_manual_refresh
        self._on_window_close = on_window_close
        self._on_retrain = on_retrain

        initial_syms = [s.strip().upper() for s in symbols if s and s.strip()]
        if not initial_syms:
            initial_syms = ["NVDA"]

        self.active_symbol = initial_syms[0]
        self._dropdown_symbols: list[str] = list(
            dict.fromkeys(initial_syms + list(self.config.quick_pick_symbols))
        )

        self._lock = threading.Lock()
        self._closed = False
        self._fetch_in_progress = False
        self._refresh_queued = False
        self._backend_ready = storage is not None
        self._next_refresh_at = _next_5m_refresh_utc(
            _utc_now(),
            interval_seconds=self.config.update_interval_seconds,
            bar_buffer_seconds=self.config.bar_close_buffer_seconds,
        )

        self._shocks: dict[str, dict[str, Any]] = {}
        self._status_flags: dict[str, str] = {
            "Market": "INIT",
            "News": "INIT",
            "LLM": "INIT",
            "Model": "INIT",
        }
        self._log_lines: deque[tuple[str, str, str]] = deque(
            maxlen=max(4, self.config.log_buffer_size)
        )
        self._log_handler = DashboardLogHandler(self._log_lines, self._lock)
        self._retraining = False
        self._alerts_enabled = True
        self._last_alert_key = ""
        self._radar_signals: list[dict[str, Any]] = []
        self._root: Optional[ctk.CTk] = None

    # ------------------------------------------------------------------
    # 1. Thread-Safe Hooks Called by `TradingApp` (Background Thread)
    # ------------------------------------------------------------------

    def attach_backend(
        self,
        storage: StorageManager,
        sentiment_scorer: Optional[SentimentScorer] = None,
    ) -> None:
        """Bind initialized StorageManager & SentimentScorer once startup finishes."""
        with self._lock:
            self._storage = storage
            self._sentiment_scorer = sentiment_scorer
            self._backend_ready = True
            self._status_flags["Model"] = "READY"
        self.add_event("Engines initialized — loading initial stock snapshot.")
        self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=True))

    def detach_backend(self) -> None:
        """Block new GUI reads and wait briefly for any in-flight DuckDB query to finish."""
        with self._lock:
            self._backend_ready = False
            self._storage = None

        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            with self._lock:
                if not self._fetch_in_progress:
                    break
            time.sleep(0.05)

    def set_status(self, component: str, state: str) -> None:
        with self._lock:
            self._status_flags[component] = state

    def add_event(self, message: str, level: str = "INFO") -> None:
        ts_str = _utc_now().astimezone(ET_ZONE).strftime("%H:%M:%S")
        with self._lock:
            self._log_lines.append((ts_str, level.upper(), message[:150]))

    def on_bar_close(self, symbol: str, bar_dict: dict[str, Any]) -> None:
        self.set_status("Market", "LIVE")
        if symbol.upper() == self.active_symbol:
            self._schedule_on_main(lambda: self._schedule_delayed_refresh(delay_ms=2000))

    def on_prediction(self, symbol: str, prediction: dict[str, Any]) -> None:
        ms = float(prediction.get("latency_ms") or 0.0)
        self.set_status("Model", f"OK ({ms:.0f}ms)")
        if str(prediction.get("confidence_tier", "")).upper() == "HIGH":
            self._play_alert_chime(f"pred:{symbol}:{prediction.get('bar_ts')}", is_shock=False)
        if symbol.upper() == self.active_symbol:
            self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=True))

    def on_dossier_updated(self, symbol: str, snapshot: dict[str, Any]) -> None:
        sec = float(snapshot.get("elapsed_seconds") or 0.0)
        self.set_status("LLM", f"OK ({sec:.1f}s)")
        if symbol.upper() == self.active_symbol:
            self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=False))

    def on_sentiment_shock(self, symbol: str, shock_payload: dict[str, Any]) -> None:
        sym = symbol.upper()
        with self._lock:
            self._shocks[sym] = dict(shock_payload)
            self._status_flags["News"] = "SHOCK"
        self._play_alert_chime(f"shock:{sym}:{shock_payload.get('triggered_at')}", is_shock=True)
        if sym == self.active_symbol:
            self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=False))

    def notify_symbol_loaded(self, symbol: str) -> None:
        """Called by TradingApp once background warm-up for a newly selected stock finishes."""
        sym = symbol.upper()
        if sym == self.active_symbol:
            self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=False))

    def on_radar_updated(self, signals: list[dict[str, Any]]) -> None:
        with self._lock:
            self._radar_signals = [dict(s) for s in signals]
        self._schedule_on_main(lambda s=list(signals): self._render_radar_strip(s))

    def set_retraining_state(self, active: bool, message: str = "") -> None:
        with self._lock:
            self._retraining = active
        if message:
            self.add_event(message)
        self._schedule_on_main(lambda a=active: self._update_retrain_button(a))

    def _play_alert_chime(self, key: str, is_shock: bool = False) -> None:
        if not self._alerts_enabled or winsound is None:
            return
        with self._lock:
            if key == self._last_alert_key:
                return
            self._last_alert_key = key

        def _beep() -> None:
            try:
                if is_shock:
                    winsound.Beep(1040, 140)
                    winsound.Beep(1320, 160)
                else:
                    winsound.Beep(880, 150)
            except Exception:
                try:
                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                except Exception:
                    pass

        threading.Thread(target=_beep, daemon=True).start()

    def request_close(self) -> None:
        """Thread-safe programmatic close (e.g., on Ctrl+C from PyCharm)."""
        self._schedule_on_main(self._handle_close)

    def _schedule_on_main(self, fn: Callable[[], None]) -> None:
        root = self._root
        if root is None or self._closed:
            return
        try:
            root.after(0, fn)
        except tk.TclError:
            pass

    def _schedule_delayed_refresh(self, delay_ms: int = 2000) -> None:
        root = self._root
        if root is None or self._closed:
            return
        try:
            root.after(delay_ms, lambda: self.trigger_refresh(reset_timer=True))
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # 2. GUI Window Construction (Main Thread Only)
    # ------------------------------------------------------------------

    def _build_window(self) -> ctk.CTk:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        root = ctk.CTk()
        root.title("Local 5-Minute Stock Intelligence & RAG Trader")
        root.geometry(self.config.window_geometry)
        root.minsize(1060, 700)
        root.configure(fg_color=BG_APP)
        root.protocol("WM_DELETE_WINDOW", self._handle_close)
        self._root = root

        # Fonts
        self._font_title = ctk.CTkFont(family="Segoe UI", size=18, weight="bold")
        self._font_section = ctk.CTkFont(family="Segoe UI", size=14, weight="bold")
        self._font_big_call = ctk.CTkFont(family="Segoe UI", size=24, weight="bold")
        self._font_price = ctk.CTkFont(family="Segoe UI", size=22, weight="bold")
        self._font_body = ctk.CTkFont(family="Segoe UI", size=13)
        self._font_body_bold = ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        self._font_small = ctk.CTkFont(family="Segoe UI", size=11)
        self._font_mono = ctk.CTkFont(family="Consolas", size=12)

        # Grid weights (row 0: top bar, row 1: radar strip, row 2: body, row 3: footer)
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(2, weight=1)

        # === TOP CONTROL BAR ===
        top = ctk.CTkFrame(root, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        top.grid_columnconfigure(6, weight=1)

        ctk.CTkLabel(
            top, text="STOCK:", font=self._font_body_bold, text_color=ACCENT_CYAN
        ).grid(row=0, column=0, padx=(14, 6), pady=10)

        self._symbol_var = tk.StringVar(value=self.active_symbol)
        self._symbol_combo = ctk.CTkComboBox(
            top,
            values=self._dropdown_symbols,
            variable=self._symbol_var,
            width=120,
            font=self._font_body_bold,
            command=self._on_combo_selected,
        )
        self._symbol_combo.grid(row=0, column=1, padx=(0, 6), pady=10)
        self._symbol_combo.bind("<Return>", lambda _e: self._on_load_clicked())

        self._load_btn = ctk.CTkButton(
            top, text="Load", width=72, font=self._font_body_bold,
            fg_color="#0284c7", hover_color="#0369a1", command=self._on_load_clicked,
        )
        self._load_btn.grid(row=0, column=2, padx=(0, 6), pady=10)

        self._refresh_btn = ctk.CTkButton(
            top, text="Refresh", width=80, font=self._font_body,
            fg_color="#334155", hover_color="#475569", command=self._on_refresh_clicked,
        )
        self._refresh_btn.grid(row=0, column=3, padx=(0, 6), pady=10)

        self._retrain_btn = ctk.CTkButton(
            top, text="Retrain Model", width=116, font=self._font_body_bold,
            fg_color="#7c3aed", hover_color="#6d28d9", command=self._on_retrain_clicked,
        )
        self._retrain_btn.grid(row=0, column=4, padx=(0, 6), pady=10)

        self._alert_btn = ctk.CTkButton(
            top, text="Alert: ON", width=82, font=self._font_small,
            fg_color="#14532d", hover_color="#166534", command=self._on_toggle_alerts,
        )
        self._alert_btn.grid(row=0, column=5, padx=(0, 10), pady=10)

        self._status_bar_label = ctk.CTkLabel(
            top, text="Market: INIT  |  News: INIT  |  LLM: INIT  |  Model: INIT",
            font=self._font_small, text_color=TEXT_MUTED,
        )
        self._status_bar_label.grid(row=0, column=6, sticky="w", padx=4, pady=10)

        self._countdown_label = ctk.CTkLabel(
            top, text="Next 5m update: --:--  |  --:-- ET",
            font=self._font_body_bold, text_color=ACCENT_CYAN,
        )
        self._countdown_label.grid(row=0, column=7, padx=(8, 14), pady=10)

        # === POOL SIGNAL RADAR STRIP (ROW 1) ===
        radar_bar = ctk.CTkFrame(root, fg_color=BG_CARD, corner_radius=8, border_width=1, border_color=BORDER_SUBTLE)
        radar_bar.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        radar_bar.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            radar_bar, text="TOP POOL SIGNALS:", font=self._font_small, text_color=ACCENT_CYAN
        ).grid(row=0, column=0, padx=(12, 8), pady=6)

        self._radar_pills_frame = ctk.CTkFrame(radar_bar, fg_color="transparent")
        self._radar_pills_frame.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=4)
        ctk.CTkLabel(
            self._radar_pills_frame,
            text="Scanning 20-stock pool...",
            font=self._font_small,
            text_color=TEXT_MUTED,
        ).pack(side="left")

        # === MAIN 2-COLUMN BODY (ROW 2) ===
        body = ctk.CTkFrame(root, fg_color="transparent")
        body.grid(row=2, column=0, sticky="nsew", padx=12, pady=0)
        body.grid_columnconfigure(0, weight=1, uniform="col")
        body.grid_columnconfigure(1, weight=1, uniform="col")
        body.grid_rowconfigure(0, weight=1)

        left_col = ctk.CTkFrame(body, fg_color="transparent")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        left_col.grid_columnconfigure(0, weight=1)
        left_col.grid_rowconfigure(2, weight=1)

        right_col = ctk.CTkFrame(body, fg_color="transparent")
        right_col.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        right_col.grid_columnconfigure(0, weight=1)
        right_col.grid_rowconfigure(0, weight=3)
        right_col.grid_rowconfigure(1, weight=2)

        self._build_prediction_card(left_col)
        self._build_market_sentiment_card(left_col)
        self._build_history_card(left_col)
        self._build_dossier_card(right_col)
        self._build_headlines_card(right_col)

        # === FOOTER STATUS BAR (ROW 3) ===
        footer = ctk.CTkFrame(root, fg_color=BG_CARD, corner_radius=8, border_width=1, border_color=BORDER_SUBTLE)
        footer.grid(row=3, column=0, sticky="ew", padx=12, pady=(8, 12))
        footer.grid_columnconfigure(0, weight=1)

        self._footer_log_label = ctk.CTkLabel(
            footer,
            text="Starting engines and warming up market & company feeds...",
            font=self._font_small,
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self._footer_log_label.grid(row=0, column=0, sticky="ew", padx=12, pady=6)

        self._last_updated_label = ctk.CTkLabel(
            footer,
            text="Last UI sync: pending",
            font=self._font_small,
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self._last_updated_label.grid(row=0, column=1, sticky="e", padx=12, pady=6)

        return root

    def _build_prediction_card(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        card.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        card.grid_columnconfigure(0, weight=1)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 4))
        hdr.grid_columnconfigure(0, weight=1)

        self._pred_title = ctk.CTkLabel(
            hdr,
            text=f"5-Minute Direction Forecast ({self.active_symbol})",
            font=self._font_section,
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self._pred_title.grid(row=0, column=0, sticky="w")

        self._pred_bar_meta = ctk.CTkLabel(
            hdr,
            text="Bar: --:--",
            font=self._font_small,
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self._pred_bar_meta.grid(row=0, column=1, sticky="e")

        callout = ctk.CTkFrame(card, fg_color=BG_ROW, corner_radius=8)
        callout.grid(row=1, column=0, sticky="ew", padx=14, pady=6)
        callout.grid_columnconfigure(1, weight=1)

        self._call_badge = ctk.CTkLabel(
            callout,
            text="  WAIT  ",
            font=self._font_big_call,
            fg_color="#334155",
            text_color=TEXT_PRIMARY,
            corner_radius=6,
            width=120,
            height=42,
        )
        self._call_badge.grid(row=0, column=0, padx=10, pady=10)

        tier_box = ctk.CTkFrame(callout, fg_color="transparent")
        tier_box.grid(row=0, column=1, sticky="w", padx=6, pady=8)

        self._tier_label = ctk.CTkLabel(
            tier_box,
            text="Confidence: Initializing...",
            font=self._font_body_bold,
            text_color=ACCENT_AMBER,
            anchor="w",
        )
        self._tier_label.pack(anchor="w")

        self._driver_label = ctk.CTkLabel(
            tier_box,
            text="Top Drivers: Waiting for bar close / trained model",
            font=self._font_small,
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self._driver_label.pack(anchor="w", pady=(2, 0))

        probs_frame = ctk.CTkFrame(card, fg_color="transparent")
        probs_frame.grid(row=2, column=0, sticky="ew", padx=14, pady=(4, 8))
        probs_frame.grid_columnconfigure(1, weight=1)

        self._prob_bars: dict[str, ctk.CTkProgressBar] = {}
        self._prob_pct_labels: dict[str, ctk.CTkLabel] = {}

        specs = [
            ("UP", "P(UP)", ACCENT_GREEN),
            ("FLAT", "P(FLAT)", ACCENT_AMBER),
            ("DOWN", "P(DOWN)", ACCENT_RED),
        ]
        for idx, (key, lbl_text, color) in enumerate(specs):
            ctk.CTkLabel(
                probs_frame,
                text=lbl_text,
                font=self._font_body_bold,
                text_color=color,
                width=65,
                anchor="w",
            ).grid(row=idx, column=0, pady=3, sticky="w")

            bar = ctk.CTkProgressBar(
                probs_frame,
                height=14,
                corner_radius=6,
                fg_color="#0f172a",
                progress_color=color,
            )
            bar.set(0.0)
            bar.grid(row=idx, column=1, sticky="ew", padx=8, pady=3)
            self._prob_bars[key] = bar

            pct = ctk.CTkLabel(
                probs_frame,
                text="  0.0%",
                font=self._font_mono,
                text_color=TEXT_PRIMARY,
                width=55,
                anchor="e",
            )
            pct.grid(row=idx, column=2, pady=3, sticky="e")
            self._prob_pct_labels[key] = pct

        self._scorecard_label = ctk.CTkLabel(
            card,
            text="Live 7d Accuracy: waiting for graded bars...",
            font=self._font_small,
            fg_color=BG_ROW,
            text_color=TEXT_MUTED,
            corner_radius=6,
            anchor="w",
            padx=10,
            height=26,
        )
        self._scorecard_label.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 10))

    def _build_market_sentiment_card(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        card.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        card.grid_columnconfigure(0, weight=1)
        card.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card,
            text="Intraday Price & Sentiment Velocity",
            font=self._font_section,
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=14, pady=(10, 6))

        left_box = ctk.CTkFrame(card, fg_color=BG_ROW, corner_radius=8)
        left_box.grid(row=1, column=0, sticky="nsew", padx=(14, 6), pady=(0, 12))

        self._price_label = ctk.CTkLabel(
            left_box,
            text="$---.-- (--)",
            font=self._font_price,
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self._price_label.pack(anchor="w", padx=12, pady=(10, 4))

        self._mkt_details_label = ctk.CTkLabel(
            left_box,
            text="5m Range: --\nBar VWAP: --\n5m Volume: --\nLast Bar: --",
            font=self._font_small,
            text_color=TEXT_MUTED,
            justify="left",
            anchor="w",
        )
        self._mkt_details_label.pack(anchor="w", padx=12, pady=(0, 10))

        right_box = ctk.CTkFrame(card, fg_color=BG_ROW, corner_radius=8)
        right_box.grid(row=1, column=1, sticky="nsew", padx=(6, 14), pady=(0, 12))

        self._sent_headline_stat = ctk.CTkLabel(
            right_box,
            text="15m Sent: +0.000",
            font=self._font_body_bold,
            text_color=ACCENT_CYAN,
            anchor="w",
        )
        self._sent_headline_stat.pack(anchor="w", padx=12, pady=(10, 4))

        self._sent_details_label = ctk.CTkLabel(
            right_box,
            text="60m / 240m: -- / --\nVelocity (15-60): --\n1h News Vol: --\nReddit Mentions: --",
            font=self._font_small,
            text_color=TEXT_MUTED,
            justify="left",
            anchor="w",
        )
        self._sent_details_label.pack(anchor="w", padx=12, pady=(0, 10))

    def _build_history_card(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        card.grid(row=2, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(0, weight=1)

        tabs = ctk.CTkTabview(
            card,
            fg_color=BG_CARD,
            segmented_button_fg_color=BG_APP,
            segmented_button_selected_color="#0284c7",
            segmented_button_unselected_color=BG_ROW,
        )
        tabs.grid(row=0, column=0, sticky="nsew", padx=10, pady=(4, 10))

        tab_graph = tabs.add("Forecast Graph")
        tab_table = tabs.add("History Table")

        tab_graph.grid_columnconfigure(0, weight=1)
        tab_graph.grid_rowconfigure(0, weight=1)

        self._chart_fig = Figure(figsize=(5.4, 2.3), dpi=96, facecolor=BG_APP)
        self._chart_ax = self._chart_fig.add_subplot(111)
        self._chart_ax.set_facecolor(BG_APP)
        self._chart_canvas = FigureCanvasTkAgg(self._chart_fig, master=tab_graph)
        self._chart_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        tab_table.grid_columnconfigure(0, weight=1)
        tab_table.grid_rowconfigure(1, weight=1)

        hdr = ctk.CTkLabel(
            tab_table,
            text=f"{'Bar ET':<9} {'Call':<5} {'Tier':<8} {'Res':<4} {'Up/Flat/Dn':<17} Top Driver",
            font=self._font_mono,
            text_color=TEXT_MUTED,
            anchor="w",
        )
        hdr.grid(row=0, column=0, sticky="ew", padx=6, pady=(2, 2))

        self._history_scroll = ctk.CTkScrollableFrame(tab_table, fg_color=BG_APP, corner_radius=6)
        self._history_scroll.grid(row=1, column=0, sticky="nsew", padx=2, pady=2)
        self._history_scroll.grid_columnconfigure(0, weight=1)

    def _build_dossier_card(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        card.grid(row=0, column=0, sticky="nsew", pady=(0, 8))
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)

        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 4))
        hdr.grid_columnconfigure(0, weight=1)

        self._dossier_title = ctk.CTkLabel(
            hdr,
            text=f"Company Summary & Catalysts ({self.active_symbol})",
            font=self._font_section,
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        self._dossier_title.grid(row=0, column=0, sticky="w")

        self._dossier_meta = ctk.CTkLabel(
            hdr,
            text="Pending LLM briefing...",
            font=self._font_small,
            text_color=TEXT_MUTED,
            anchor="e",
        )
        self._dossier_meta.grid(row=0, column=1, sticky="e")

        bias_row = ctk.CTkFrame(card, fg_color=BG_ROW, corner_radius=6)
        bias_row.grid(row=1, column=0, sticky="ew", padx=14, pady=(2, 6))
        bias_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            bias_row,
            text="Macro / News Bias:",
            font=self._font_body_bold,
            text_color=TEXT_PRIMARY,
        ).grid(row=0, column=0, padx=(10, 8), pady=6)

        self._bias_bar = ctk.CTkProgressBar(
            bias_row,
            height=12,
            corner_radius=6,
            fg_color="#0f172a",
            progress_color=ACCENT_AMBER,
        )
        self._bias_bar.set(0.5)
        self._bias_bar.grid(row=0, column=1, sticky="ew", padx=6, pady=6)

        self._bias_val_label = ctk.CTkLabel(
            bias_row,
            text=" +0.00 ",
            font=self._font_mono,
            text_color=ACCENT_AMBER,
            width=64,
        )
        self._bias_val_label.grid(row=0, column=2, padx=(4, 10), pady=6)

        self._dossier_scroll = ctk.CTkScrollableFrame(card, fg_color=BG_APP, corner_radius=6)
        self._dossier_scroll.grid(row=2, column=0, sticky="nsew", padx=12, pady=(2, 12))
        self._dossier_scroll.grid_columnconfigure(0, weight=1)

        self._dossier_summary_label = ctk.CTkLabel(
            self._dossier_scroll,
            text="Waiting for Loop 1 (SEC filings + news + Ollama) to synthesize the company dossier...",
            font=self._font_body,
            text_color=TEXT_MUTED,
            justify="left",
            anchor="nw",
            wraplength=540,
        )
        self._dossier_summary_label.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 8))

        self._catalysts_frame = ctk.CTkFrame(self._dossier_scroll, fg_color="transparent")
        self._catalysts_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(4, 6))

        self._risks_frame = ctk.CTkFrame(self._dossier_scroll, fg_color="transparent")
        self._risks_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(4, 10))

    def _build_headlines_card(self, parent: ctk.CTkFrame) -> None:
        card = ctk.CTkFrame(parent, fg_color=BG_CARD, corner_radius=10, border_width=1, border_color=BORDER_SUBTLE)
        card.grid(row=1, column=0, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            card,
            text="Live News & Sentiment Feed (FinSense-ModernBERT)",
            font=self._font_section,
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 4))

        self._shock_banner = ctk.CTkLabel(
            card,
            text="",
            font=self._font_small,
            fg_color="#581c87",
            text_color="#f5d0fe",
            corner_radius=6,
            anchor="w",
            padx=10,
        )

        self._headlines_scroll = ctk.CTkScrollableFrame(card, fg_color=BG_APP, corner_radius=6)
        self._headlines_scroll.grid(row=2, column=0, sticky="nsew", padx=12, pady=(4, 12))
        self._headlines_scroll.grid_columnconfigure(0, weight=1)

    # ------------------------------------------------------------------
    # 3. User Actions (Stock Selection, Manual Refresh, Retrain, Charts)
    # ------------------------------------------------------------------

    def _on_combo_selected(self, choice: str) -> None:
        self._switch_symbol(choice)

    def _on_load_clicked(self) -> None:
        self._switch_symbol(self._symbol_var.get())

    def _switch_symbol(self, raw_symbol: str) -> None:
        sym = "".join(ch for ch in raw_symbol.strip().upper() if ch.isalnum() or ch in (".", "-"))
        if not sym:
            return

        self.active_symbol = sym
        self._symbol_var.set(sym)

        if sym not in self._dropdown_symbols:
            self._dropdown_symbols.insert(0, sym)
            self._symbol_combo.configure(values=self._dropdown_symbols)

        self._pred_title.configure(text=f"5-Minute Direction Forecast ({sym})")
        self._dossier_title.configure(text=f"Company Summary & Catalysts ({sym})")
        self.add_event(f"Selected {sym} — loading data and refreshing view...")

        if self._on_select_symbol is not None:
            try:
                self._on_select_symbol(sym)
            except Exception as exc:
                self.add_event(f"Error switching to {sym}: {exc}", level="ERROR")

        self.trigger_refresh(reset_timer=True)

    def _on_refresh_clicked(self) -> None:
        self.add_event(f"Manual refresh requested for {self.active_symbol}.")
        if self._on_manual_refresh is not None:
            try:
                self._on_manual_refresh(self.active_symbol)
            except Exception as exc:
                self.add_event(f"Manual backend refresh error: {exc}", level="WARNING")
        self.trigger_refresh(reset_timer=True)

    def _on_retrain_clicked(self) -> None:
        if self._retraining:
            self.add_event("Retraining is already in progress.")
            return
        if self._on_retrain is None:
            self.add_event("Retrain hook is not connected.", level="WARNING")
            return
        self.set_retraining_state(True, "Starting gated model retraining (unloading Ollama VRAM)...")
        try:
            self._on_retrain()
        except Exception as exc:
            self.set_retraining_state(False, f"Failed to start retraining: {exc}")

    def _update_retrain_button(self, active: bool) -> None:
        if self._closed:
            return
        if active:
            self._retrain_btn.configure(text="Training...", state="disabled", fg_color="#4c1d95")
        else:
            self._retrain_btn.configure(text="Retrain Model", state="normal", fg_color="#7c3aed")

    def _on_toggle_alerts(self) -> None:
        self._alerts_enabled = not self._alerts_enabled
        if self._alerts_enabled:
            self._alert_btn.configure(text="Alert: ON", fg_color="#14532d", hover_color="#166534")
        else:
            self._alert_btn.configure(text="Alert: OFF", fg_color="#334155", hover_color="#475569")

    def _render_radar_strip(self, signals: list[dict[str, Any]]) -> None:
        if self._closed:
            return
        for w in self._radar_pills_frame.winfo_children():
            w.destroy()
        if not signals:
            ctk.CTkLabel(
                self._radar_pills_frame,
                text="No pool signals yet — waiting for next 5m scan.",
                font=self._font_small,
                text_color=TEXT_MUTED,
            ).pack(side="left")
            return

        for sig in signals[:5]:
            sym = str(sig.get("symbol", "")).upper()
            cls = str(sig.get("predicted_class", "FLAT")).upper()
            tier = str(sig.get("confidence_tier", "LOW")).upper()
            p_best = max(float(sig.get("p_up", 0.0)), float(sig.get("p_down", 0.0))) * 100.0
            bg = "#15803d" if (cls == "UP" and tier != "LOW") else (
                "#b91c1c" if (cls == "DOWN" and tier != "LOW") else "#334155"
            )
            label = f"{sym} {cls} {p_best:.0f}% [{tier[:3]}]"
            ctk.CTkButton(
                self._radar_pills_frame,
                text=label,
                height=24,
                width=128,
                font=self._font_small,
                fg_color=bg,
                hover_color="#0284c7",
                command=lambda s=sym: self._switch_symbol(s),
            ).pack(side="left", padx=(0, 6))

    def _redraw_forecast_chart(self, recent_preds: list[dict[str, Any]]) -> None:
        ax = self._chart_ax
        ax.clear()
        ax.set_facecolor(BG_APP)

        if not recent_preds:
            ax.text(
                0.5, 0.5, "Waiting for 5-minute forecast history...",
                color=TEXT_MUTED, ha="center", va="center", fontsize=10,
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            self._chart_canvas.draw_idle()
            return

        ordered = list(reversed(recent_preds[:24]))
        xs = list(range(len(ordered)))
        p_up = [float(r.get("p_up", 0.0)) * 100.0 for r in ordered]
        p_dn = [float(r.get("p_down", 0.0)) * 100.0 for r in ordered]
        labels = [_fmt_et(r.get("bar_ts")).replace(" ET", "") for r in ordered]

        ax.plot(xs, p_up, color=ACCENT_GREEN, linewidth=2.0, marker="o", markersize=3.5, label="P(UP)")
        ax.plot(xs, p_dn, color=ACCENT_RED, linewidth=2.0, marker="o", markersize=3.5, label="P(DOWN)")
        ax.fill_between(xs, p_up, p_dn, where=[u >= d for u, d in zip(p_up, p_dn)], color=ACCENT_GREEN, alpha=0.10)
        ax.fill_between(xs, p_up, p_dn, where=[d > u for u, d in zip(p_up, p_dn)], color=ACCENT_RED, alpha=0.10)

        for i, row in enumerate(ordered):
            hit = row.get("is_hit")
            tier = str(row.get("confidence_tier", "LOW")).upper()
            if pd.notna(hit) and tier in ("MODERATE", "HIGH"):
                y_val = p_up[i] if str(row.get("predicted_class", "")).upper() == "UP" else p_dn[i]
                ax.scatter(
                    [i], [y_val],
                    s=42,
                    color="#4ade80" if bool(hit) else "#fb7185",
                    edgecolors="#ffffff",
                    linewidths=0.8,
                    zorder=5,
                )

        ax.axhline(52.0, color=ACCENT_CYAN, linestyle="--", linewidth=0.9, alpha=0.6)
        ax.axhline(60.0, color=ACCENT_AMBER, linestyle=":", linewidth=1.0, alpha=0.75)

        ax.set_ylim(0, 100)
        ax.set_ylabel("Prob %", color=TEXT_MUTED, fontsize=8)
        step = max(1, len(xs) // 6)
        ax.set_xticks(xs[::step])
        ax.set_xticklabels(labels[::step], color=TEXT_MUTED, fontsize=7.5)
        ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=7.5)
        ax.grid(color=BORDER_SUBTLE, linestyle="-", linewidth=0.5, alpha=0.45)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(BORDER_SUBTLE)
        ax.legend(
            loc="upper left", frameon=False, fontsize=7.5,
            labelcolor=TEXT_PRIMARY, ncol=2,
        )
        self._chart_fig.tight_layout(pad=0.6)
        self._chart_canvas.draw_idle()

    # ------------------------------------------------------------------
    # 4. Non-Blocking DuckDB Fetch & 5-Minute Clock Loop
    # ------------------------------------------------------------------

    def trigger_refresh(self, reset_timer: bool = False) -> None:
        """Fetch latest data for `active_symbol` off the UI thread and redraw cards."""
        if self._closed:
            return

        if reset_timer:
            self._next_refresh_at = _next_5m_refresh_utc(
                _utc_now(),
                interval_seconds=self.config.update_interval_seconds,
                bar_buffer_seconds=self.config.bar_close_buffer_seconds,
            )

        with self._lock:
            if not self._backend_ready or self._storage is None:
                return
            if self._fetch_in_progress:
                self._refresh_queued = True
                return
            self._fetch_in_progress = True
            self._refresh_queued = False
            sym = self.active_symbol

        threading.Thread(
            target=self._fetch_snapshot_worker,
            args=(sym,),
            name=f"gui_fetch_{sym}",
            daemon=True,
        ).start()

    def _fetch_snapshot_worker(self, symbol: str) -> None:
        try:
            with self._lock:
                storage = self._storage
                scorer = self._sentiment_scorer
                last_shock = self._shocks.get(symbol)

            if storage is None:
                return

            now = _utc_now()
            bars = storage.get_recent_bars(symbol, limit=78)
            preds_df = storage.get_recent_predictions(symbol, limit=max(24, self.config.history_rows))
            accuracy_stats = storage.get_accuracy_stats(symbol=symbol, lookback_days=7)
            radar_signals = storage.get_top_latest_signals(limit=5)
            sent_df = storage.get_sentiment_window(symbol, as_of=now, lookback_minutes=960)
            social_df = storage.get_latest_social_metrics(symbol, as_of=now, lookback_hours=24)
            dossier = storage.get_latest_dossier(symbol, as_of=now)

            if scorer is not None:
                sent_feats = scorer.get_live_sentiment_features(symbol, as_of=now)
            else:
                sent_feats = compute_decayed_sentiment_features(sent_df, as_of=now)

            latest_bar: Optional[dict[str, Any]] = None
            prev_close: Optional[float] = None
            if not bars.empty:
                latest_bar = bars.iloc[-1].to_dict()
                if len(bars) >= 2:
                    prev_close = float(bars.iloc[-2]["close"])

            recent_preds = preds_df.to_dict(orient="records") if not preds_df.empty else []
            recent_headlines = (
                sent_df.tail(self.config.headline_rows).iloc[::-1].to_dict(orient="records")
                if not sent_df.empty
                else []
            )
            social_summary = (
                social_df.groupby("source", as_index=False).last().to_dict(orient="records")
                if not social_df.empty
                else []
            )

            view = _SymbolViewData(
                symbol=symbol,
                latest_bar=latest_bar,
                prev_close=prev_close,
                latest_prediction=recent_preds[0] if recent_preds else None,
                recent_predictions=recent_preds,
                sentiment_features=sent_feats,
                recent_headlines=recent_headlines,
                social_summary=social_summary,
                dossier=dossier,
                last_shock=last_shock,
                accuracy_stats=accuracy_stats,
                radar_signals=radar_signals,
                synced_at=now,
            )
            self._schedule_on_main(lambda v=view: self._apply_view(v))
        except Exception as exc:
            if self._closed or "already closed" in str(exc).lower():
                return
            self.add_event(f"UI refresh error for {symbol}: {exc}", level="WARNING")
        finally:
            with self._lock:
                self._fetch_in_progress = False
                should_rerun = self._refresh_queued
                self._refresh_queued = False
            if should_rerun and not self._closed:
                self._schedule_on_main(lambda: self.trigger_refresh(reset_timer=False))

    def _apply_view(self, view: _SymbolViewData) -> None:
        """Render fetched DuckDB snapshot into all widgets (main thread only)."""
        if self._closed or view.symbol != self.active_symbol:
            return

        now = _utc_now()
        self._pred_title.configure(text=f"5-Minute Direction Forecast ({view.symbol})")
        self._dossier_title.configure(text=f"Company Summary & Catalysts ({view.symbol})")

        # --- 1. Prediction Card ---
        pred = view.latest_prediction
        if pred is None:
            self._call_badge.configure(text="  WAIT  ", fg_color="#334155", text_color=TEXT_PRIMARY)
            self._tier_label.configure(
                text=f"No 5m prediction for {view.symbol} yet",
                text_color=ACCENT_AMBER,
            )
            self._driver_label.configure(
                text=f"Fetching recent bars & computing initial forecast for {view.symbol}..."
            )
            self._pred_bar_meta.configure(text="Bar: pending")
            for k in ("UP", "FLAT", "DOWN"):
                self._prob_bars[k].set(0.0)
                self._prob_pct_labels[k].configure(text="  0.0%")
        else:
            cls = str(pred.get("predicted_class", "FLAT")).upper()
            tier = str(pred.get("confidence_tier", "LOW")).upper()
            p_up = float(pred.get("p_up", 0.0))
            p_flat = float(pred.get("p_flat", 0.0))
            p_down = float(pred.get("p_down", 0.0))

            badge_bg = {
                "UP": "#15803d",
                "DOWN": "#b91c1c",
                "FLAT": "#a16207",
            }.get(cls, "#334155")
            tier_color = {
                "HIGH": ACCENT_GREEN,
                "MODERATE": ACCENT_CYAN,
                "LOW": ACCENT_AMBER,
            }.get(tier, TEXT_MUTED)

            self._call_badge.configure(text=f"  {cls}  ", fg_color=badge_bg, text_color="#ffffff")
            tier_text = f"Confidence: {tier}" + (" (No-Trade Zone)" if tier == "LOW" else "")
            self._tier_label.configure(text=tier_text, text_color=tier_color)
            self._driver_label.configure(
                text=f"Top Drivers: {pred.get('top_driver') or 'n/a'}  |  Model: {pred.get('model_version', 'n/a')}"
            )
            self._pred_bar_meta.configure(
                text=f"Bar: {_fmt_et(pred.get('bar_ts'))} ({_fmt_age(pred.get('predicted_at'), now)})"
            )

            self._prob_bars["UP"].set(max(0.0, min(1.0, p_up)))
            self._prob_bars["FLAT"].set(max(0.0, min(1.0, p_flat)))
            self._prob_bars["DOWN"].set(max(0.0, min(1.0, p_down)))
            self._prob_pct_labels["UP"].configure(text=f"{p_up * 100.0:5.1f}%")
            self._prob_pct_labels["FLAT"].configure(text=f"{p_flat * 100.0:5.1f}%")
            self._prob_pct_labels["DOWN"].configure(text=f"{p_down * 100.0:5.1f}%")

        st = view.accuracy_stats or {}
        if st.get("actionable_count", 0) > 0:
            hi_txt = f" | HIGH Hit: {st['high_hit_rate']:.1f}%" if st.get("high_hit_rate") is not None else ""
            net_bps = float(st.get("sim_net_bps", 0.0))
            sc_color = ACCENT_GREEN if net_bps >= 0 else ACCENT_RED
            self._scorecard_label.configure(
                text=(
                    f"Live 7d ({view.symbol}): {st['actionable_hit_rate']:.1f}% Hit "
                    f"({st['actionable_hits']}/{st['actionable_count']} calls)  |  "
                    f"Sim Net: {net_bps:+.1f} bps{hi_txt}"
                ),
                text_color=sc_color,
            )
        else:
            self._scorecard_label.configure(
                text=f"Live 7d ({view.symbol}): {st.get('graded_total', 0)} bars graded (0 actionable calls yet)",
                text_color=TEXT_MUTED,
            )

        # --- 2. Market & Sentiment Card ---
        bar = view.latest_bar
        if bar is not None:
            close_px = float(bar["close"])
            open_px = float(bar["open"])
            high_px = float(bar["high"])
            low_px = float(bar["low"])
            vol = float(bar["volume"])
            vwap_raw = bar.get("vwap")
            vwap = float(vwap_raw) if vwap_raw is not None and pd.notna(vwap_raw) else None

            ref_prev = view.prev_close if (view.prev_close and view.prev_close > 0) else open_px
            chg_pct = ((close_px - ref_prev) / ref_prev * 100.0) if ref_prev > 0 else 0.0
            p_color = ACCENT_GREEN if chg_pct >= 0 else ACCENT_RED
            self._price_label.configure(text=f"${close_px:,.2f}  ({chg_pct:+.2f}%)", text_color=p_color)

            if vwap and vwap > 0:
                v_diff = (close_px - vwap) / vwap * 100.0
                vwap_line = f"Bar VWAP: ${vwap:,.2f} ({v_diff:+.2f}%)"
            else:
                vwap_line = "Bar VWAP: n/a"

            self._mkt_details_label.configure(
                text=(
                    f"5m Range: ${low_px:,.2f} – ${high_px:,.2f}\n"
                    f"{vwap_line}\n"
                    f"5m Volume: {vol:,.0f}\n"
                    f"Last Bar: {_fmt_et(bar.get('ts'))}"
                )
            )
        else:
            self._price_label.configure(text="$---.--", text_color=TEXT_MUTED)
            self._mkt_details_label.configure(
                text="5m Range: waiting for bars...\nBar VWAP: --\n5m Volume: --\nLast Bar: --"
            )

        sf = view.sentiment_features
        d15 = float(sf.get("sent_decay_15m", 0.0))
        d60 = float(sf.get("sent_decay_60m", 0.0))
        d240 = float(sf.get("sent_decay_240m", 0.0))
        vel = float(sf.get("sent_velocity_short_mid", 0.0))
        vol_z = float(sf.get("news_volume_zscore", 0.0))
        news_cnt = int(sf.get("news_count_window", 0.0))

        s_color = ACCENT_GREEN if d15 > 0.12 else (ACCENT_RED if d15 < -0.12 else ACCENT_AMBER)
        self._sent_headline_stat.configure(text=f"15m Sentiment: {d15:+.3f}", text_color=s_color)

        if view.social_summary:
            soc = view.social_summary[0]
            rank_v = soc.get("rank")
            rank_s = f" (Rank #{int(rank_v)})" if rank_v is not None and pd.notna(rank_v) else ""
            reddit_line = f"Reddit Mentions: {int(soc.get('mentions', 0))}{rank_s}"
        else:
            reddit_line = "Reddit Mentions: n/a"

        self._sent_details_label.configure(
            text=(
                f"60m / 240m: {d60:+.3f} / {d240:+.3f}\n"
                f"Velocity (15m-60m): {vel:+.3f}\n"
                f"1h News Vol: {news_cnt} (z={vol_z:+.2f})\n"
                f"{reddit_line}"
            )
        )

        # --- 3. Forecast Graph, Radar Strip & History Table ---
        self._redraw_forecast_chart(view.recent_predictions)
        if view.radar_signals:
            self._render_radar_strip(view.radar_signals)

        for w in self._history_scroll.winfo_children():
            w.destroy()

        if not view.recent_predictions:
            ctk.CTkLabel(
                self._history_scroll,
                text="No 5-minute forecasts recorded yet for this ticker.",
                font=self._font_small,
                text_color=TEXT_MUTED,
            ).pack(anchor="w", padx=8, pady=8)
        else:
            for row in view.recent_predictions[: self.config.history_rows]:
                cls = str(row.get("predicted_class", "FLAT")).upper()
                tier = str(row.get("confidence_tier", "LOW")).upper()
                hit = row.get("is_hit")
                res_tag = "WIN" if (pd.notna(hit) and bool(hit)) else ("LOSS" if pd.notna(hit) else "---")
                c_color = ACCENT_GREEN if cls == "UP" else (ACCENT_RED if cls == "DOWN" else ACCENT_AMBER)
                probs = (
                    f"{float(row.get('p_up', 0)) * 100:4.0f}/"
                    f"{float(row.get('p_flat', 0)) * 100:4.0f}/"
                    f"{float(row.get('p_down', 0)) * 100:4.0f}%"
                )
                line = (
                    f"{_fmt_et(row.get('bar_ts')):<9} {cls:<5} {tier[:7]:<8} {res_tag:<4} "
                    f"{probs:<17} {str(row.get('top_driver') or 'n/a')[:32]}"
                )
                ctk.CTkLabel(
                    self._history_scroll,
                    text=line,
                    font=self._font_mono,
                    text_color=c_color if tier != "LOW" else TEXT_MUTED,
                    anchor="w",
                ).pack(fill="x", padx=6, pady=2)

        # --- 4. Loop 1 Company Dossier ---
        for w in self._catalysts_frame.winfo_children():
            w.destroy()
        for w in self._risks_frame.winfo_children():
            w.destroy()

        dossier = view.dossier
        if dossier is None:
            self._dossier_meta.configure(text="Pending Ollama briefing...")
            self._bias_bar.set(0.5)
            self._bias_bar.configure(progress_color=ACCENT_AMBER)
            self._bias_val_label.configure(text=" +0.00 ", text_color=ACCENT_AMBER)
            self._dossier_summary_label.configure(
                text=(
                    f"No LLM dossier stored for {view.symbol} yet.\n"
                    f"Ensure Ollama is running (`ollama serve`) — Loop 1 is fetching SEC filings and news."
                ),
                text_color=TEXT_MUTED,
            )
        else:
            bias = max(-1.0, min(1.0, float(dossier.get("macro_bias", 0.0))))
            b_color = ACCENT_GREEN if bias > 0.12 else (ACCENT_RED if bias < -0.12 else ACCENT_AMBER)
            self._bias_bar.set((bias + 1.0) / 2.0)
            self._bias_bar.configure(progress_color=b_color)
            self._bias_val_label.configure(text=f" {bias:+.2f} ", text_color=b_color)
            self._dossier_meta.configure(
                text=f"{dossier.get('model_name', 'ollama')}  |  {_fmt_age(dossier.get('generated_at'), now)}"
            )
            self._dossier_summary_label.configure(
                text=str(dossier.get("summary_md", "")).strip(),
                text_color=TEXT_PRIMARY,
            )

            catalysts = dossier.get("catalysts") or []
            if catalysts:
                ctk.CTkLabel(
                    self._catalysts_frame,
                    text="Active Catalysts",
                    font=self._font_body_bold,
                    text_color=ACCENT_GREEN,
                    anchor="w",
                ).pack(anchor="w", pady=(4, 2))
                for c in catalysts[:5]:
                    ctk.CTkLabel(
                        self._catalysts_frame,
                        text=f"+  {c}",
                        font=self._font_body,
                        text_color="#bbf7d0",
                        justify="left",
                        anchor="w",
                        wraplength=520,
                    ).pack(anchor="w", padx=(6, 0), pady=1)

            risks = dossier.get("risks") or []
            if risks:
                ctk.CTkLabel(
                    self._risks_frame,
                    text="Key Risks",
                    font=self._font_body_bold,
                    text_color=ACCENT_RED,
                    anchor="w",
                ).pack(anchor="w", pady=(6, 2))
                for r in risks[:5]:
                    ctk.CTkLabel(
                        self._risks_frame,
                        text=f"-  {r}",
                        font=self._font_body,
                        text_color="#fecaca",
                        justify="left",
                        anchor="w",
                        wraplength=520,
                    ).pack(anchor="w", padx=(6, 0), pady=1)

        # --- 5. Live Scored Headlines ---
        if view.last_shock is not None:
            sh = view.last_shock
            self._shock_banner.configure(
                text=(
                    f"SHOCK ALERT ({_fmt_age(sh.get('triggered_at'), now)} | "
                    f"pol={float(sh.get('polarity', 0.0)):+.2f} | z={float(sh.get('news_volume_zscore', 0.0)):+.2f}): "
                    f"{str(sh.get('headline', ''))[:85]}"
                )
            )
            self._shock_banner.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 4))
        else:
            self._shock_banner.grid_forget()

        for w in self._headlines_scroll.winfo_children():
            w.destroy()

        if not view.recent_headlines:
            ctk.CTkLabel(
                self._headlines_scroll,
                text="No scored headlines recorded in the last 16 hours.",
                font=self._font_small,
                text_color=TEXT_MUTED,
            ).pack(anchor="w", padx=8, pady=8)
        else:
            for item in view.recent_headlines[: self.config.headline_rows]:
                pol = float(item.get("polarity", 0.0))
                p_bg = "#14532d" if pol > 0.15 else ("#7f1d1d" if pol < -0.15 else "#422006")
                p_fg = "#86efac" if pol > 0.15 else ("#fca5a5" if pol < -0.15 else "#fde68a")

                row_f = ctk.CTkFrame(self._headlines_scroll, fg_color=BG_ROW, corner_radius=6)
                row_f.pack(fill="x", padx=4, pady=3)
                row_f.grid_columnconfigure(1, weight=1)

                ctk.CTkLabel(
                    row_f,
                    text=f"{pol:+.2f}",
                    font=self._font_mono,
                    fg_color=p_bg,
                    text_color=p_fg,
                    corner_radius=4,
                    width=54,
                ).grid(row=0, column=0, padx=(8, 8), pady=6, sticky="n")

                src = str(item.get("source", "")).split(":")[-1]
                age = _fmt_age(item.get("published_at"), now)
                headline_text = f"{item.get('headline', '')}  [{src} • {age}]"
                ctk.CTkLabel(
                    row_f,
                    text=headline_text,
                    font=self._font_small,
                    text_color=TEXT_PRIMARY,
                    justify="left",
                    anchor="w",
                    wraplength=470,
                ).grid(row=0, column=1, sticky="ew", padx=(0, 8), pady=6)

        self._last_updated_label.configure(
            text=f"Last UI sync: {_fmt_et(view.synced_at, include_seconds=True)}"
        )

    def _tick_clock(self) -> None:
        """Lightweight 1-second heartbeat updating countdown, status badges & log line."""
        if self._closed or self._root is None:
            return

        now = _utc_now()
        remaining = int((self._next_refresh_at - now).total_seconds())
        if remaining <= 0:
            self.trigger_refresh(reset_timer=True)
            remaining = int((self._next_refresh_at - now).total_seconds())

        mins, secs = divmod(max(0, remaining), 60)
        self._countdown_label.configure(
            text=f"Next 5m update: {mins:02d}:{secs:02d}  |  {_fmt_et(now, include_seconds=True)}"
        )

        with self._lock:
            status_str = "  |  ".join(f"{k}: {v}" for k, v in self._status_flags.items())
            last_log = self._log_lines[-1] if self._log_lines else None

        self._status_bar_label.configure(text=status_str)
        if last_log is not None:
            ts_s, lvl, msg = last_log
            color = ACCENT_RED if lvl in ("ERROR", "CRITICAL") else (
                ACCENT_AMBER if lvl == "WARNING" else TEXT_MUTED
            )
            self._footer_log_label.configure(text=f"{ts_s} [{lvl}] {msg}", text_color=color)

        try:
            self._root.after(1000, self._tick_clock)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # 5. Main-Thread Run Loop & Clean Shutdown
    # ------------------------------------------------------------------

    def _attach_log_handler(self) -> None:
        if not self.config.intercept_root_logs:
            return
        root_logger = logging.getLogger()
        if self._log_handler not in root_logger.handlers:
            root_logger.addHandler(self._log_handler)

    def _detach_log_handler(self) -> None:
        root_logger = logging.getLogger()
        if self._log_handler in root_logger.handlers:
            root_logger.removeHandler(self._log_handler)

    def _handle_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._detach_log_handler()
        if self._on_window_close is not None:
            try:
                self._on_window_close()
            except Exception:
                pass
        if self._root is not None:
            try:
                self._root.quit()
                self._root.destroy()
            except Exception:
                pass

    def run_blocking(self) -> None:
        """Build and run the CustomTkinter event loop on the main thread."""
        self._attach_log_handler()
        root = self._build_window()
        if self._backend_ready:
            root.after(200, lambda: self.trigger_refresh(reset_timer=True))
        root.after(1000, self._tick_clock)
        try:
            root.mainloop()
        finally:
            self._closed = True
            self._detach_log_handler()


LiveDashboard = StockDashboardGUI


# ----------------------------------------------------------------------
# Quick Local Visual Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_dir = Path("data/store_smoke_test")

    with StorageManager(
        duckdb_path=test_dir / "gui_test.duckdb",
        lancedb_dir=test_dir / "gui_lancedb",
        embedding_dim=4,
    ) as store:
        now = _utc_now().replace(second=0, microsecond=0)
        store.upsert_bars_5m(
            pd.DataFrame(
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
        )
        store.upsert_sentiment_events(
            [
                {
                    "event_id": "gui_evt_1",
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
                    "event_id": "gui_evt_2",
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

        gui = StockDashboardGUI(storage=store, symbols=["NVDA", "AAPL", "MSFT"])
        gui.set_status("Market", "LIVE")
        gui.set_status("News", "OK")
        gui.set_status("LLM", "OK (2.8s)")
        gui.set_status("Model", "OK (18ms)")
        gui.run_blocking()