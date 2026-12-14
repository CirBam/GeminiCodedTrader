"""Central configuration hub wiring .env secrets and hardware defaults to all modules."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from alpaca.data.enums import DataFeed
from dotenv import load_dotenv

from data.text_feeds import TextFeedConfig
from engines.dossier_llm import DossierConfig
from engines.predictor import PredictorConfig
from engines.sentiment_scorer import SentimentScorerConfig
from pipeline.feature_builder import FeatureConfig
from pipeline.train_model import TrainingConfig
from ui.dashboard import DashboardConfig

PROJECT_ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# Environment Parsing Helpers
# ----------------------------------------------------------------------


def _env_str(name: str, default: str = "") -> str:
    val = os.getenv(name)
    return val.strip() if val is not None and val.strip() != "" else default


def _env_optional_str(name: str) -> Optional[str]:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return None
    return val.strip()


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return int(val.strip())


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return float(val.strip())


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_bool(name: str) -> Optional[bool]:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return None
    low = val.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return None


def _env_csv_tuple(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    items = [item.strip().upper() for item in val.split(",") if item.strip()]
    return tuple(dict.fromkeys(items)) if items else default


def _env_int_tuple(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    items = [int(item.strip()) for item in val.split(",") if item.strip()]
    return tuple(sorted(set(items))) if items else default


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _parse_alpaca_feed(raw: str) -> DataFeed:
    key = raw.strip().upper()
    mapping = {
        "IEX": DataFeed.IEX,
        "SIP": DataFeed.SIP,
        "DELAYED_SIP": getattr(DataFeed, "DELAYED_SIP", DataFeed.IEX),
    }
    return mapping.get(key, DataFeed.IEX)


# ----------------------------------------------------------------------
# Unified Application Configuration
# ----------------------------------------------------------------------


@dataclass(slots=True)
class AppConfig:
    """Top-level configuration object consumed by `main.py` and offline scripts."""

    # Watchlist & Benchmarks
    target_symbols: tuple[str, ...]
    benchmark_symbols: tuple[str, ...]

    # Storage & Logging Paths
    duckdb_path: Path
    lancedb_dir: Path
    model_dir: Path
    log_file: Path
    log_level: str

    # Hardware & Storage Tuning
    duckdb_memory_limit: str
    duckdb_threads: int
    embedding_dim: int

    # Market Feed Credentials & Live Bar Settings
    alpaca_api_key: str
    alpaca_secret_key: str
    massive_api_key: Optional[str]
    alpaca_feed: DataFeed
    bar_grace_seconds: float
    warmup_days: int

    # Component Sub-Configs (Single Source of Truth)
    text_feeds: TextFeedConfig
    sentiment: SentimentScorerConfig
    dossier: DossierConfig
    feature: FeatureConfig
    predictor: PredictorConfig
    training: TrainingConfig
    dashboard: DashboardConfig

    def missing_live_keys(self) -> list[str]:
        """Return names of required keys missing for full live operation."""
        missing: list[str] = []
        if not self.alpaca_api_key:
            missing.append("ALPACA_API_KEY")
        if not self.alpaca_secret_key:
            missing.append("ALPACA_SECRET_KEY")
        return missing


def load_config(
    env_file: Optional[str | Path] = None,
    symbols_override: Optional[Sequence[str]] = None,
) -> AppConfig:
    """Load `.env`, apply defaults, and construct a synchronized `AppConfig`."""
    dotenv_path = Path(env_file) if env_file is not None else (PROJECT_ROOT / ".env")
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)
    else:
        load_dotenv(override=False)

    # --- 1. Watchlist & Benchmarks ---
    if symbols_override:
        cleaned = [s.strip().upper() for s in symbols_override if s and s.strip()]
        target_symbols = tuple(dict.fromkeys(cleaned))
    else:
        target_symbols = _env_csv_tuple("TARGET_SYMBOLS", ("NVDA",))

    if not target_symbols:
        raise ValueError("At least one target ticker must be configured in TARGET_SYMBOLS.")

    benchmark_symbols = _env_csv_tuple("BENCHMARK_SYMBOLS", ("SPY", "QQQ"))

    # --- 2. Paths & Hardware Allocation (Ryzen 7 7700X / RTX 5060 Ti 16GB / 64GB RAM) ---
    duckdb_path = _resolve_path(_env_str("DUCKDB_PATH", "data/store/market_state.duckdb"))
    lancedb_dir = _resolve_path(_env_str("LANCEDB_DIR", "data/store/lancedb"))
    model_dir = _resolve_path(_env_str("MODEL_DIR", "models"))
    log_file = _resolve_path(_env_str("LOG_FILE", "logs/trading_ai.log"))
    log_level = _env_str("LOG_LEVEL", "INFO").upper()

    duckdb_memory_limit = _env_str("DUCKDB_MEMORY_LIMIT", "8GB")
    duckdb_threads = _env_int("DUCKDB_THREADS", 8)
    lgbm_threads = _env_int("LGBM_THREADS", 8)
    embedding_dim = _env_int("EMBEDDING_DIM", 768)

    # --- 3. Shared Signal, Decay & Confidence Parameters ---
    half_lives = _env_int_tuple("SENTIMENT_HALF_LIVES_MIN", (15, 60, 240))
    sent_vol_window = _env_int("SENTIMENT_VOL_WINDOW_MIN", 60)
    sent_baseline_days = _env_int("SENTIMENT_BASELINE_DAYS", 30)

    dead_zone_atr_mult = _env_float("DEAD_ZONE_ATR_MULT", 0.25)
    moderate_conf = _env_float("MODERATE_CONFIDENCE_THRESHOLD", 0.52)
    high_conf = _env_float("HIGH_CONFIDENCE_THRESHOLD", 0.60)
    min_dir_margin = _env_float("MIN_DIRECTIONAL_MARGIN", 0.04)

    # --- 4. API Credentials & Market Feed Settings ---
    alpaca_api_key = _env_str("ALPACA_API_KEY", "")
    alpaca_secret_key = _env_str("ALPACA_SECRET_KEY", "")
    massive_api_key = _env_optional_str("MASSIVE_API_KEY")
    alpaca_feed = _parse_alpaca_feed(_env_str("ALPACA_FEED", "IEX"))
    bar_grace_seconds = _env_float("BAR_GRACE_SECONDS", 6.0)
    warmup_days = _env_int("WARMUP_DAYS", 5)

    # --- 5. Sub-Component Configs ---
    text_feeds_cfg = TextFeedConfig(
        sec_identity=_env_str(
            "SEC_IDENTITY",
            "LocalQuantResearch researcher@example.com",
        ),
        finnhub_api_key=_env_optional_str("FINNHUB_API_KEY"),
        marketaux_api_key=_env_optional_str("MARKETAUX_API_KEY"),
        stockgeist_api_key=_env_optional_str("STOCKGEIST_API_KEY"),
        finnhub_poll_seconds=_env_int("FINNHUB_POLL_SECONDS", 60),
        marketaux_poll_seconds=_env_int("MARKETAUX_POLL_SECONDS", 900),
        social_poll_seconds=_env_int("SOCIAL_POLL_SECONDS", 300),
        filings_poll_seconds=_env_int("FILINGS_POLL_SECONDS", 3600),
        apewisdom_pages=_env_int("APEWISDOM_PAGES", 3),
    )

    sentiment_cfg = SentimentScorerConfig(
        model_name=_env_str(
            "SENTIMENT_MODEL",
            "AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis",
        ),
        device=_env_str("SENTIMENT_DEVICE", "auto"),
        batch_size=_env_int("SENTIMENT_BATCH_SIZE", 32),
        max_length=_env_int("SENTIMENT_MAX_LENGTH", 192),
        half_lives_minutes=half_lives,
        volume_window_minutes=sent_vol_window,
        volume_baseline_days=sent_baseline_days,
        shock_polarity_threshold=_env_float("SHOCK_POLARITY_THRESHOLD", 0.72),
        shock_volume_z_threshold=_env_float("SHOCK_VOLUME_Z_THRESHOLD", 2.5),
    )

    # Tip: If increasing OLLAMA_NUM_CTX to 32768, set RETRIEVAL_DEVICE=cpu in .env
    # so BGE embeddings/reranker run in your 64GB RAM and leave 100% VRAM for Qwen 3.
    dossier_cfg = DossierConfig(
        ollama_base_url=_env_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=_env_str("OLLAMA_MODEL", "qwen3:14b"),
        ollama_num_ctx=_env_int("OLLAMA_NUM_CTX", 16384),
        ollama_keep_alive=_env_str("OLLAMA_KEEP_ALIVE", "30m"),
        ollama_timeout_seconds=_env_float("OLLAMA_TIMEOUT_SECONDS", 120.0),
        ollama_think=_env_optional_bool("OLLAMA_THINK"),
        embedding_model=_env_str("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        reranker_model=_env_str("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        retrieval_device=_env_str("RETRIEVAL_DEVICE", "auto"),
        embed_batch_size=_env_int("EMBED_BATCH_SIZE", 32),
        rerank_batch_size=_env_int("RERANK_BATCH_SIZE", 16),
        retrieval_candidates_per_bucket=_env_int("RETRIEVAL_CANDIDATES_PER_BUCKET", 10),
        rerank_top_k=_env_int("RERANK_TOP_K", 8),
        refresh_interval_seconds=_env_int("DOSSIER_REFRESH_SECONDS", 1800),
        shock_cooldown_seconds=_env_int("DOSSIER_SHOCK_COOLDOWN_SECONDS", 180),
    )

    feature_cfg = FeatureConfig(
        benchmark_symbols=benchmark_symbols,
        bar_duration_minutes=5,
        half_lives_minutes=half_lives,
        sentiment_volume_window_minutes=sent_vol_window,
        sentiment_baseline_days=sent_baseline_days,
        dead_zone_atr_mult=dead_zone_atr_mult,
        min_dead_zone_pct=_env_float("MIN_DEAD_ZONE_PCT", 0.0003),
        max_label_gap_minutes=_env_int("MAX_LABEL_GAP_MINUTES", 10),
    )

    predictor_cfg = PredictorConfig(
        model_dir=model_dir,
        benchmark_symbols=benchmark_symbols,
        bars_lookback=_env_int("PREDICTOR_BARS_LOOKBACK", 160),
        moderate_confidence_threshold=moderate_conf,
        high_confidence_threshold=high_conf,
        min_directional_margin=min_dir_margin,
        auto_reload_models=_env_bool("AUTO_RELOAD_MODELS", True),
        top_drivers_count=_env_int("TOP_DRIVERS_COUNT", 2),
    )

    training_cfg = TrainingConfig(
        duckdb_path=duckdb_path,
        lancedb_dir=lancedb_dir,
        model_dir=model_dir,
        benchmark_symbols=benchmark_symbols,
        n_splits=_env_int("TRAIN_WALK_FORWARD_SPLITS", 5),
        embargo_bars=_env_int("TRAIN_EMBARGO_BARS", 12),
        calibration_method=_env_str("TRAIN_CALIBRATION_METHOD", "sigmoid"),
        moderate_confidence_threshold=moderate_conf,
        high_confidence_threshold=high_conf,
        min_directional_margin=min_dir_margin,
        n_jobs=lgbm_threads,
    )

    dashboard_cfg = DashboardConfig(
        refresh_per_second=_env_float("DASHBOARD_REFRESH_HZ", 1.5),
        storage_sync_seconds=_env_float("DASHBOARD_SYNC_SECONDS", 2.0),
        history_rows=_env_int("DASHBOARD_HISTORY_ROWS", 7),
        headline_rows=_env_int("DASHBOARD_HEADLINE_ROWS", 6),
        log_buffer_size=_env_int("DASHBOARD_LOG_LINES", 5),
        use_alt_screen=_env_bool("DASHBOARD_ALT_SCREEN", False),
        intercept_root_logs=_env_bool("DASHBOARD_INTERCEPT_LOGS", True),
    )

    return AppConfig(
        target_symbols=target_symbols,
        benchmark_symbols=benchmark_symbols,
        duckdb_path=duckdb_path,
        lancedb_dir=lancedb_dir,
        model_dir=model_dir,
        log_file=log_file,
        log_level=log_level,
        duckdb_memory_limit=duckdb_memory_limit,
        duckdb_threads=duckdb_threads,
        embedding_dim=embedding_dim,
        alpaca_api_key=alpaca_api_key,
        alpaca_secret_key=alpaca_secret_key,
        massive_api_key=massive_api_key,
        alpaca_feed=alpaca_feed,
        bar_grace_seconds=bar_grace_seconds,
        warmup_days=warmup_days,
        text_feeds=text_feeds_cfg,
        sentiment=sentiment_cfg,
        dossier=dossier_cfg,
        feature=feature_cfg,
        predictor=predictor_cfg,
        training=training_cfg,
        dashboard=dashboard_cfg,
    )


# ----------------------------------------------------------------------
# Quick Local Verification (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    cfg = load_config()
    print("=== Loaded Local Stock AI Configuration ===")
    print(f"Project Root      : {PROJECT_ROOT}")
    print(f"Targets           : {cfg.target_symbols}")
    print(f"Benchmarks        : {cfg.benchmark_symbols}")
    print(f"DuckDB Path       : {cfg.duckdb_path} ({cfg.duckdb_memory_limit}, {cfg.duckdb_threads} threads)")
    print(f"LanceDB Dir       : {cfg.lancedb_dir} (dim={cfg.embedding_dim})")
    print(f"Models Dir        : {cfg.model_dir}")
    print(f"Alpaca Feed       : {cfg.alpaca_feed.value} (key_set={bool(cfg.alpaca_api_key)})")
    print(f"Massive Key Set   : {bool(cfg.massive_api_key)}")
    print(f"Finnhub Key Set   : {bool(cfg.text_feeds.finnhub_api_key)}")
    print(f"Marketaux Key Set : {bool(cfg.text_feeds.marketaux_api_key)}")
    print(f"Sentiment Model   : {cfg.sentiment.model_name} (device={cfg.sentiment.device})")
    print(f"Ollama LLM        : {cfg.dossier.ollama_model} @ {cfg.dossier.ollama_base_url} (ctx={cfg.dossier.ollama_num_ctx})")
    print(f"Confidence Gates  : MOD>={cfg.predictor.moderate_confidence_threshold:.0%}, HIGH>={cfg.predictor.high_confidence_threshold:.0%}")

    missing = cfg.missing_live_keys()
    if missing:
        print(f"WARNING: Missing required live keys in .env: {', '.join(missing)}")
    else:
        print("OK: Required live market credentials detected.")