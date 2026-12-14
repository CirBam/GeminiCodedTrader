"""Shared deterministic feature engineering and 3-class labeling (live + training)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

from engines.sentiment_scorer import compute_decayed_sentiment_features

logger = logging.getLogger(__name__)

EPS = 1e-9

try:
    ET_ZONE: timezone | ZoneInfo = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:
    # Fallback on Windows environments without the `tzdata` package installed.
    logger.warning(
        "tzdata not installed; falling back to fixed UTC-5 for Eastern session features. "
        "Run `pip install tzdata` for DST-accurate session timestamps."
    )
    ET_ZONE = timezone(timedelta(hours=-5))


def _ensure_utc_ts(ts: datetime | pd.Timestamp) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _safe_div(num: pd.Series | np.ndarray, den: pd.Series | np.ndarray, fill: float = 0.0) -> np.ndarray:
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    out = np.full_like(num_arr, fill, dtype=np.float64)
    valid = np.isfinite(num_arr) & np.isfinite(den_arr) & (np.abs(den_arr) > EPS)
    np.divide(num_arr, den_arr, out=out, where=valid)
    return out


@dataclass(slots=True)
class FeatureConfig:
    """Parameters governing technical windows, sentiment decay, and 3-class labels."""

    benchmark_symbols: tuple[str, ...] = ("SPY", "QQQ")
    bar_duration_minutes: int = 5
    half_lives_minutes: tuple[int, ...] = (15, 60, 240)
    sentiment_volume_window_minutes: int = 60
    sentiment_baseline_days: int = 30

    # Target labeling controls
    dead_zone_atr_mult: float = 0.25
    min_dead_zone_pct: float = 0.0003      # 3 bps floor to filter micro-tick noise
    max_label_gap_minutes: int = 10        # Exclude overnight/halt gaps from 5m labels

    # Minimum warm-up bars required before rows are considered training-ready
    min_warmup_bars: int = 36
    max_dossier_age_hours: float = 24.0
    max_social_age_hours: float = 6.0


def get_feature_columns(config: Optional[FeatureConfig] = None) -> list[str]:
    """Return the canonical ordered list of feature columns for training & inference."""
    cfg = config or FeatureConfig()
    sorted_hl = tuple(sorted(int(h) for h in cfg.half_lives_minutes))

    cols: list[str] = [
        # Price returns & momentum
        "ret_1b",
        "ret_2b",
        "ret_3b",
        "ret_6b",
        "ret_12b",
        "ret_24b",
        "ema_9_21_diff_pct",
        "close_to_ema9_pct",
        "rsi_14",
        "bb_z_20",
        # Candle microstructure
        "body_to_range",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "bar_clv",
        "bar_range_pct",
        # Volatility & VWAP
        "atr_14_pct",
        "vol_ratio_6_24",
        "bar_vwap_dist_pct",
        "session_vwap_dist_pct",
        "session_vwap_slope_3b",
        # Scale-invariant volume dynamics (IEX <-> SIP safe)
        "rel_vol_12",
        "rel_vol_36",
        "log_vol_z_24",
        "signed_rel_vol_12",
        # Session & time-of-day regime
        "tod_sin",
        "tod_cos",
        "minutes_since_open_norm",
        "is_first_30m",
        "is_last_30m",
        "is_regular_hours",
    ]

    # Benchmark relative strength & correlation
    for bench in cfg.benchmark_symbols:
        b = bench.lower()
        cols.extend(
            [
                f"bench_{b}_ret_1b",
                f"bench_{b}_ret_3b",
                f"bench_{b}_ret_6b",
                f"excess_ret_1b_{b}",
                f"excess_ret_3b_{b}",
                f"corr_24b_{b}",
            ]
        )

    # Time-decayed sentiment velocity (matches engines/sentiment_scorer.py)
    for hl in sorted_hl:
        cols.append(f"sent_decay_{hl}m")
        cols.append(f"sent_mass_{hl}m")
    cols.extend(
        [
            "sent_velocity_short_mid",
            "sent_velocity_short_long",
            "sent_latest_polarity",
            "sent_minutes_since_last",
            "news_count_window",
            "news_volume_zscore",
        ]
    )

    # Social attention & Loop 1 fundamental regime
    cols.extend(
        [
            "social_log_mentions",
            "social_mention_delta_1h",
            "social_mention_zscore_24h",
            "social_inv_rank",
            "macro_bias",
            "dossier_age_hours",
        ]
    )

    return cols


# ----------------------------------------------------------------------
# 1. Core Price, VWAP, Volume & Benchmark Feature Computations
# ----------------------------------------------------------------------


def _prepare_bars_df(bars_df: pd.DataFrame) -> pd.DataFrame:
    df = bars_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values("ts").drop_duplicates(subset=["ts"], keep="last").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    if "vwap" not in df.columns:
        df["vwap"] = np.nan
    else:
        df["vwap"] = pd.to_numeric(df["vwap"], errors="coerce").astype(np.float64)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    df["vwap"] = df["vwap"].where(df["vwap"].notna() & (df["vwap"] > 0), typical_price)
    return df


def _compute_price_and_benchmark_features(
    target_bars: pd.DataFrame,
    benchmark_bars: Mapping[str, pd.DataFrame],
    config: FeatureConfig,
) -> pd.DataFrame:
    """Compute all price, candle, volatility, VWAP, volume, time, and benchmark features."""
    df = _prepare_bars_df(target_bars)
    out = pd.DataFrame(index=df.index)
    out["ts"] = df["ts"]

    open_p = df["open"]
    high_p = df["high"]
    low_p = df["low"]
    close_p = df["close"]
    vol = df["volume"].clip(lower=0.0)
    bar_vwap = df["vwap"]

    # --- Returns ---
    log_close = np.log(close_p.clip(lower=EPS))
    for k in (1, 2, 3, 6, 12, 24):
        out[f"ret_{k}b"] = log_close.diff(k)

    # --- EMAs, RSI(14), Bollinger Z-Score(20) ---
    ema_9 = close_p.ewm(span=9, adjust=False, min_periods=1).mean()
    ema_21 = close_p.ewm(span=21, adjust=False, min_periods=1).mean()
    out["ema_9_21_diff_pct"] = _safe_div(ema_9 - ema_21, close_p)
    out["close_to_ema9_pct"] = _safe_div(close_p - ema_9, ema_9)

    delta = close_p.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = _safe_div(avg_gain, avg_loss, fill=np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge case where avg_loss == 0 and avg_gain > 0 -> RSI = 100; both 0 -> 50.
    rsi = np.where((avg_loss <= EPS) & (avg_gain > EPS), 100.0, rsi)
    rsi = np.where((avg_loss <= EPS) & (avg_gain <= EPS), 50.0, rsi)
    out["rsi_14"] = (rsi - 50.0) / 50.0  # Centered in [-1.0, +1.0]

    sma_20 = close_p.rolling(20, min_periods=5).mean()
    std_20 = close_p.rolling(20, min_periods=5).std(ddof=0)
    out["bb_z_20"] = np.clip(_safe_div(close_p - sma_20, std_20), -5.0, 5.0)

    # --- Candle Microstructure ---
    bar_range = (high_p - low_p).clip(lower=0.0)
    upper_body = np.maximum(open_p, close_p)
    lower_body = np.minimum(open_p, close_p)

    out["body_to_range"] = _safe_div(close_p - open_p, bar_range)
    out["upper_wick_ratio"] = _safe_div(high_p - upper_body, bar_range)
    out["lower_wick_ratio"] = _safe_div(lower_body - low_p, bar_range)
    out["bar_clv"] = _safe_div((close_p - low_p) - (high_p - close_p), bar_range)
    out["bar_range_pct"] = _safe_div(bar_range, close_p)

    # --- Volatility (Wilder ATR 14 + short/long volatility regime) ---
    prev_close = close_p.shift(1)
    tr = pd.concat(
        [
            high_p - low_p,
            (high_p - prev_close).abs(),
            (low_p - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()
    out["atr_14_pct"] = _safe_div(atr_14, close_p)

    vol_6 = out["ret_1b"].rolling(6, min_periods=3).std(ddof=0)
    vol_24 = out["ret_1b"].rolling(24, min_periods=6).std(ddof=0)
    out["vol_ratio_6_24"] = np.clip(_safe_div(vol_6, vol_24, fill=1.0), 0.0, 5.0)

    # --- Bar VWAP & Daily-Reset Session VWAP ---
    out["bar_vwap_dist_pct"] = _safe_div(close_p - bar_vwap, bar_vwap)

    et_ts = df["ts"].dt.tz_convert(ET_ZONE)
    session_dates = et_ts.dt.date
    pv = bar_vwap * vol
    cum_pv = pv.groupby(session_dates).cumsum()
    cum_vol = vol.groupby(session_dates).cumsum()
    session_vwap = pd.Series(
        _safe_div(cum_pv, cum_vol, fill=np.nan), index=df.index
    ).fillna(bar_vwap)

    out["session_vwap_dist_pct"] = _safe_div(close_p - session_vwap, session_vwap)
    out["session_vwap_slope_3b"] = np.log(session_vwap.clip(lower=EPS)).diff(3).fillna(0.0)

    # --- Scale-Invariant Volume Dynamics (IEX <-> SIP consistent) ---
    vol_ma_12 = vol.rolling(12, min_periods=3).mean()
    vol_ma_36 = vol.rolling(36, min_periods=6).mean()
    out["rel_vol_12"] = np.clip(_safe_div(vol, vol_ma_12, fill=1.0), 0.0, 10.0)
    out["rel_vol_36"] = np.clip(_safe_div(vol, vol_ma_36, fill=1.0), 0.0, 10.0)

    log_vol = np.log1p(vol)
    lv_mean_24 = log_vol.rolling(24, min_periods=6).mean()
    lv_std_24 = log_vol.rolling(24, min_periods=6).std(ddof=0)
    out["log_vol_z_24"] = np.clip(_safe_div(log_vol - lv_mean_24, lv_std_24), -5.0, 5.0)
    out["signed_rel_vol_12"] = np.sign(close_p - open_p) * np.log1p(out["rel_vol_12"])

    # --- Session & Time-of-Day Cyclical Features (US/Eastern) ---
    minutes_of_day = (et_ts.dt.hour * 60 + et_ts.dt.minute).astype(np.float64)
    # Regular US market session: 09:30 (570) to 16:00 (960) = 390 minutes.
    mins_since_open = minutes_of_day - 570.0
    angle = 2.0 * math.pi * (minutes_of_day / 1440.0)
    out["tod_sin"] = np.sin(angle)
    out["tod_cos"] = np.cos(angle)
    out["minutes_since_open_norm"] = np.clip(mins_since_open / 390.0, -1.0, 2.0)
    out["is_first_30m"] = ((mins_since_open >= 0.0) & (mins_since_open < 30.0)).astype(np.float64)
    out["is_last_30m"] = ((mins_since_open >= 360.0) & (mins_since_open < 390.0)).astype(np.float64)
    out["is_regular_hours"] = ((mins_since_open >= 0.0) & (mins_since_open < 390.0)).astype(np.float64)

    # --- Benchmark Alignment (Causal Backward merge_asof) ---
    bench_lookup = {k.upper(): v for k, v in benchmark_bars.items()}
    for bench in config.benchmark_symbols:
        b_upper = bench.upper()
        b_lower = bench.lower()
        b_df = bench_lookup.get(b_upper)

        if b_df is None or b_df.empty:
            out[f"bench_{b_lower}_ret_1b"] = 0.0
            out[f"bench_{b_lower}_ret_3b"] = 0.0
            out[f"bench_{b_lower}_ret_6b"] = 0.0
            out[f"excess_ret_1b_{b_lower}"] = out["ret_1b"]
            out[f"excess_ret_3b_{b_lower}"] = out["ret_3b"]
            out[f"corr_24b_{b_lower}"] = 0.0
            continue

        b_clean = _prepare_bars_df(b_df)
        b_log = np.log(b_clean["close"].clip(lower=EPS))
        b_feats = pd.DataFrame(
            {
                "ts": b_clean["ts"],
                f"bench_{b_lower}_ret_1b": b_log.diff(1),
                f"bench_{b_lower}_ret_3b": b_log.diff(3),
                f"bench_{b_lower}_ret_6b": b_log.diff(6),
            }
        )
        aligned = pd.merge_asof(
            out[["ts"]],
            b_feats,
            on="ts",
            direction="backward",
            tolerance=pd.Timedelta(minutes=10),
        )
        b_r1 = aligned[f"bench_{b_lower}_ret_1b"].fillna(0.0)
        b_r3 = aligned[f"bench_{b_lower}_ret_3b"].fillna(0.0)
        b_r6 = aligned[f"bench_{b_lower}_ret_6b"].fillna(0.0)

        out[f"bench_{b_lower}_ret_1b"] = b_r1.to_numpy(dtype=np.float64)
        out[f"bench_{b_lower}_ret_3b"] = b_r3.to_numpy(dtype=np.float64)
        out[f"bench_{b_lower}_ret_6b"] = b_r6.to_numpy(dtype=np.float64)
        out[f"excess_ret_1b_{b_lower}"] = out["ret_1b"] - out[f"bench_{b_lower}_ret_1b"]
        out[f"excess_ret_3b_{b_lower}"] = out["ret_3b"] - out[f"bench_{b_lower}_ret_3b"]

        corr = out["ret_1b"].rolling(24, min_periods=12).corr(pd.Series(out[f"bench_{b_lower}_ret_1b"]))
        out[f"corr_24b_{b_lower}"] = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out


# ----------------------------------------------------------------------
# 2. Social Attention & Loop 1 Dossier Helpers (Live + Batch Parity)
# ----------------------------------------------------------------------


def _prepare_social_series(social_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Aggregate social snapshots by timestamp across sources (preferring latest per source)."""
    if social_df is None or social_df.empty:
        return pd.DataFrame(columns=["ts", "mentions", "rank"])

    df = social_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["mentions"] = pd.to_numeric(df["mentions"], errors="coerce").fillna(0.0)
    if "rank" in df.columns:
        df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    else:
        df["rank"] = np.nan

    # Sum mentions across distinct sources per timestamp bucket; keep best (lowest) rank.
    df["ts_bucket"] = df["ts"].dt.floor("5min")
    grouped = (
        df.groupby("ts_bucket", as_index=False)
        .agg(
            ts=("ts", "max"),
            mentions=("mentions", "sum"),
            rank=("rank", "min"),
        )
        .sort_values("ts")
        .reset_index(drop=True)
    )
    return grouped[["ts", "mentions", "rank"]]


def _compute_social_features_at_timestamps(
    bar_as_of: pd.Series,
    social_df: Optional[pd.DataFrame],
    config: FeatureConfig,
) -> pd.DataFrame:
    """Compute causal social attention velocity features for each bar's `as_of` cutoff."""
    n = len(bar_as_of)
    empty = pd.DataFrame(
        {
            "social_log_mentions": np.zeros(n, dtype=np.float64),
            "social_mention_delta_1h": np.zeros(n, dtype=np.float64),
            "social_mention_zscore_24h": np.zeros(n, dtype=np.float64),
            "social_inv_rank": np.zeros(n, dtype=np.float64),
        }
    )
    grouped = _prepare_social_series(social_df)
    if grouped.empty or n == 0:
        return empty

    # Compute rolling causal stats on the social timeline before aligning to bars.
    g = grouped.set_index("ts").sort_index()
    log_m = np.log1p(g["mentions"].clip(lower=0.0))
    roll_mean_24h = log_m.rolling("24h", min_periods=3).mean()
    roll_std_24h = log_m.rolling("24h", min_periods=3).std(ddof=0)

    g["social_log_mentions"] = log_m
    g["social_mention_zscore_24h"] = np.clip(
        _safe_div(log_m - roll_mean_24h, roll_std_24h.clip(lower=0.25)),
        -5.0,
        5.0,
    )
    # Inverse rank in (0, 1]: rank #1 -> 1.0, rank #100 -> 0.01, unranked -> 0.0.
    g["social_inv_rank"] = np.where(
        g["rank"].notna() & (g["rank"] > 0),
        1.0 / g["rank"],
        0.0,
    )
    g_reset = g.reset_index()

    # Align current snapshot and 1-hour-ago snapshot causally via merge_asof.
    left_now = pd.DataFrame({"as_of": pd.to_datetime(bar_as_of, utc=True)}).reset_index(drop=True)
    left_1h = pd.DataFrame(
        {"as_of_1h": left_now["as_of"] - pd.Timedelta(hours=1)}
    )

    aligned_now = pd.merge_asof(
        left_now,
        g_reset[["ts", "social_log_mentions", "social_mention_zscore_24h", "social_inv_rank"]],
        left_on="as_of",
        right_on="ts",
        direction="backward",
        tolerance=pd.Timedelta(hours=config.max_social_age_hours),
    )
    aligned_1h = pd.merge_asof(
        left_1h,
        g_reset[["ts", "social_log_mentions"]].rename(
            columns={"social_log_mentions": "social_log_mentions_1h"}
        ),
        left_on="as_of_1h",
        right_on="ts",
        direction="backward",
        tolerance=pd.Timedelta(hours=config.max_social_age_hours),
    )

    now_log = aligned_now["social_log_mentions"].fillna(0.0).to_numpy(dtype=np.float64)
    prev_log = aligned_1h["social_log_mentions_1h"].fillna(now_log).to_numpy(dtype=np.float64)

    return pd.DataFrame(
        {
            "social_log_mentions": now_log,
            "social_mention_delta_1h": now_log - prev_log,
            "social_mention_zscore_24h": aligned_now["social_mention_zscore_24h"]
            .fillna(0.0)
            .to_numpy(dtype=np.float64),
            "social_inv_rank": aligned_now["social_inv_rank"]
            .fillna(0.0)
            .to_numpy(dtype=np.float64),
        }
    )


def _compute_batch_sentiment_features(
    bar_as_of: pd.Series,
    sentiment_df: Optional[pd.DataFrame],
    config: FeatureConfig,
) -> pd.DataFrame:
    """Two-pointer exact causal sentiment decay matching `engines/sentiment_scorer.py`."""
    sorted_hl = tuple(sorted(int(h) for h in config.half_lives_minutes))
    n = len(bar_as_of)

    cols: dict[str, np.ndarray] = {}
    for hl in sorted_hl:
        cols[f"sent_decay_{hl}m"] = np.zeros(n, dtype=np.float64)
        cols[f"sent_mass_{hl}m"] = np.zeros(n, dtype=np.float64)
    cols["sent_velocity_short_mid"] = np.zeros(n, dtype=np.float64)
    cols["sent_velocity_short_long"] = np.zeros(n, dtype=np.float64)
    cols["sent_latest_polarity"] = np.zeros(n, dtype=np.float64)
    cols["sent_minutes_since_last"] = np.full(
        n, float(max(sorted_hl, default=240)), dtype=np.float64
    )
    cols["news_count_window"] = np.zeros(n, dtype=np.float64)
    cols["news_volume_zscore"] = np.zeros(n, dtype=np.float64)

    if sentiment_df is None or sentiment_df.empty or n == 0:
        return pd.DataFrame(cols)

    ev = sentiment_df.copy()
    ev["published_at"] = pd.to_datetime(ev["published_at"], utc=True)
    ev = ev.sort_values("published_at").reset_index(drop=True)

    ev_ns = ev["published_at"].astype("int64").to_numpy(dtype=np.int64)
    ev_pol = pd.to_numeric(ev["polarity"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    bar_ns = pd.to_datetime(bar_as_of, utc=True).astype("int64").to_numpy(dtype=np.int64)

    max_hl = max(sorted_hl)
    lookback_min = max(max_hl * 4, config.sentiment_volume_window_minutes)
    lookback_ns = int(lookback_min * 60 * 1_000_000_000)
    baseline_ns = int(config.sentiment_baseline_days * 24 * 3600 * 1_000_000_000)
    vol_win_min = float(config.sentiment_volume_window_minutes)
    ln2 = math.log(2.0)

    # Pre-index hourly counts for causal baseline estimation (matches SentimentScorer).
    ev_hour_ns = ev["published_at"].dt.floor("h").astype("int64").to_numpy(dtype=np.int64)

    n_ev = len(ev_ns)
    left = 0
    right = 0
    base_left = 0

    for i in range(n):
        t_ns = bar_ns[i]
        while right < n_ev and ev_ns[right] <= t_ns:
            right += 1

        win_start = t_ns - lookback_ns
        while left < right and ev_ns[left] <= win_start:
            left += 1

        base_start = t_ns - baseline_ns
        while base_left < right and ev_ns[base_left] <= base_start:
            base_left += 1

        if left >= right:
            continue

        slice_ns = ev_ns[left:right]
        slice_pol = ev_pol[left:right]
        ages_min = np.maximum((t_ns - slice_ns) / 60_000_000_000.0, 0.0)

        decay_means: list[float] = []
        for hl in sorted_hl:
            weights = np.exp(-ln2 * ages_min / float(hl))
            w_sum = float(weights.sum())
            w_mean = float(np.dot(weights, slice_pol) / w_sum) if w_sum > EPS else 0.0
            cols[f"sent_decay_{hl}m"][i] = w_mean
            cols[f"sent_mass_{hl}m"][i] = w_sum
            decay_means.append(w_mean)

        short_v = decay_means[0]
        mid_v = decay_means[1] if len(decay_means) > 1 else short_v
        long_v = decay_means[-1]
        cols["sent_velocity_short_mid"][i] = short_v - mid_v
        cols["sent_velocity_short_long"][i] = short_v - long_v

        latest_idx = int(np.argmin(ages_min))
        cols["sent_latest_polarity"][i] = float(slice_pol[latest_idx])
        cols["sent_minutes_since_last"][i] = float(ages_min[latest_idx])

        recent_count = float(np.sum(ages_min <= vol_win_min))
        cols["news_count_window"][i] = recent_count

        # Causal hourly volume baseline matching SentimentScorer._estimate_hourly_news_baseline
        if right > base_left:
            span_hours = (ev_ns[right - 1] - ev_ns[base_left]) / 3_600_000_000_000.0
        else:
            span_hours = 0.0

        if span_hours >= 24.0:
            _, counts_nz = np.unique(ev_hour_ns[base_left:right], return_counts=True)
            total_hours = max(int(math.ceil(span_hours)), len(counts_nz))
            mean_h = float(counts_nz.sum()) / float(total_hours)
            sum_sq = float(np.sum((counts_nz - mean_h) ** 2)) + float(
                total_hours - len(counts_nz)
            ) * (mean_h ** 2)
            std_h = math.sqrt(max(0.0, sum_sq / float(total_hours)))

            scale = vol_win_min / 60.0
            exp_mean = mean_h * scale
            exp_std = max(std_h * math.sqrt(scale), 0.5)
            cols["news_volume_zscore"][i] = (recent_count - exp_mean) / exp_std
        else:
            cols["news_volume_zscore"][i] = max(0.0, recent_count - 1.0) / 1.5

    return pd.DataFrame(cols)


def _compute_batch_dossier_features(
    bar_as_of: pd.Series,
    dossiers_df: Optional[pd.DataFrame],
    config: FeatureConfig,
) -> pd.DataFrame:
    """Align historical Loop 1 dossier snapshots causally to each bar's `as_of`."""
    n = len(bar_as_of)
    if dossiers_df is None or dossiers_df.empty or n == 0:
        return pd.DataFrame(
            {
                "macro_bias": np.zeros(n, dtype=np.float64),
                "dossier_age_hours": np.full(n, config.max_dossier_age_hours, dtype=np.float64),
            }
        )

    d = dossiers_df.copy()
    d["generated_at"] = pd.to_datetime(d["generated_at"], utc=True)
    d["macro_bias"] = pd.to_numeric(d["macro_bias"], errors="coerce").fillna(0.0)
    d = d.sort_values("generated_at")[["generated_at", "macro_bias"]]

    left = pd.DataFrame({"as_of": pd.to_datetime(bar_as_of, utc=True)}).reset_index(drop=True)
    aligned = pd.merge_asof(
        left,
        d,
        left_on="as_of",
        right_on="generated_at",
        direction="backward",
    )

    age_hours = (
        (aligned["as_of"] - aligned["generated_at"]).dt.total_seconds() / 3600.0
    ).fillna(config.max_dossier_age_hours)
    age_hours = np.clip(age_hours.to_numpy(dtype=np.float64), 0.0, config.max_dossier_age_hours)

    return pd.DataFrame(
        {
            "macro_bias": aligned["macro_bias"].fillna(0.0).to_numpy(dtype=np.float64),
            "dossier_age_hours": age_hours,
        }
    )


# ----------------------------------------------------------------------
# 3. Public Live Inference Builder (Matches `engines/predictor.py`)
# ----------------------------------------------------------------------


def build_live_feature_row(
    target_bars: pd.DataFrame,
    benchmark_bars: Mapping[str, pd.DataFrame],
    sentiment_feats: Mapping[str, float],
    social_df: pd.DataFrame,
    dossier: Optional[dict[str, Any]],
    as_of: datetime,
    config: Optional[FeatureConfig] = None,
) -> dict[str, float]:
    """Build a single causal feature dictionary for live 5-minute bar-close inference.

    Signature matches `engines.predictor.FeatureBuilderFn` directly.
    """
    cfg = config or FeatureConfig()
    cutoff = _ensure_utc_ts(as_of)

    price_frame = _compute_price_and_benchmark_features(
        target_bars=target_bars,
        benchmark_bars=benchmark_bars,
        config=cfg,
    )
    if price_frame.empty:
        raise ValueError("Cannot build live feature row from empty `target_bars`.")

    last_row = price_frame.iloc[-1].drop(labels=["ts"]).to_dict()
    features: dict[str, float] = {k: float(v) if pd.notna(v) else np.nan for k, v in last_row.items()}

    # Inject pre-computed decayed sentiment features from SentimentScorer.
    for key, val in sentiment_feats.items():
        features[str(key)] = float(val) if val is not None and pd.notna(val) else 0.0

    # Social attention features at `as_of`.
    social_row = _compute_social_features_at_timestamps(
        bar_as_of=pd.Series([cutoff]),
        social_df=social_df,
        config=cfg,
    ).iloc[0]
    for key, val in social_row.items():
        features[str(key)] = float(val)

    # Loop 1 dossier regime & staleness.
    if dossier is not None and dossier.get("generated_at") is not None:
        gen_ts = _ensure_utc_ts(dossier["generated_at"])
        age_h = max(0.0, (cutoff - gen_ts).total_seconds() / 3600.0)
        features["macro_bias"] = float(dossier.get("macro_bias", 0.0))
        features["dossier_age_hours"] = float(min(age_h, cfg.max_dossier_age_hours))
    else:
        features["macro_bias"] = 0.0
        features["dossier_age_hours"] = float(cfg.max_dossier_age_hours)

    # Ensure every canonical column exists in deterministic order.
    ordered: dict[str, float] = {}
    for col in get_feature_columns(cfg):
        val = features.get(col, 0.0)
        ordered[col] = float(val) if val is not None and np.isfinite(val) else np.nan
    return ordered


# ----------------------------------------------------------------------
# 4. Public Batch Training Dataset & 3-Class Label Builder
# ----------------------------------------------------------------------


def compute_3class_targets(
    bars_df: pd.DataFrame,
    atr_14_pct: pd.Series,
    config: Optional[FeatureConfig] = None,
) -> pd.DataFrame:
    """Generate volatility-adjusted 3-class labels (`-1`=DOWN, `0`=FLAT, `1`=UP).

    Masks out overnight or halted gaps (> `max_label_gap_minutes`) as NaN so
    the 5-minute model never trains on multi-hour or overnight jumps.
    """
    cfg = config or FeatureConfig()
    close_p = bars_df["close"].astype(np.float64)
    ts = pd.to_datetime(bars_df["ts"], utc=True)

    next_close = close_p.shift(-1)
    next_ts = ts.shift(-1)
    gap_minutes = (next_ts - ts).dt.total_seconds() / 60.0

    fwd_ret = _safe_div(next_close - close_p, close_p, fill=np.nan)
    valid_step = (
        gap_minutes.notna()
        & (gap_minutes > 0.0)
        & (gap_minutes <= float(cfg.max_label_gap_minutes))
        & np.isfinite(fwd_ret)
    )

    dead_zone = np.maximum(
        atr_14_pct.to_numpy(dtype=np.float64) * cfg.dead_zone_atr_mult,
        cfg.min_dead_zone_pct,
    )

    target = np.full(len(bars_df), np.nan, dtype=np.float64)
    target = np.where(valid_step & (fwd_ret > dead_zone), 1.0, target)
    target = np.where(valid_step & (fwd_ret < -dead_zone), -1.0, target)
    target = np.where(
        valid_step & (fwd_ret >= -dead_zone) & (fwd_ret <= dead_zone),
        0.0,
        target,
    )

    return pd.DataFrame(
        {
            "fwd_ret_5m": np.where(valid_step, fwd_ret, np.nan),
            "dead_zone": dead_zone,
            "target": target,
        },
        index=bars_df.index,
    )


def build_training_dataset(
    target_bars: pd.DataFrame,
    benchmark_bars: Mapping[str, pd.DataFrame],
    sentiment_df: Optional[pd.DataFrame] = None,
    social_df: Optional[pd.DataFrame] = None,
    dossiers_df: Optional[pd.DataFrame] = None,
    config: Optional[FeatureConfig] = None,
    drop_unlabeled: bool = True,
) -> pd.DataFrame:
    """Build the complete leak-free feature + 3-class label DataFrame for walk-forward training."""
    cfg = config or FeatureConfig()
    if target_bars is None or target_bars.empty:
        raise ValueError("Cannot build training dataset from empty `target_bars`.")

    clean_bars = _prepare_bars_df(target_bars)
    price_frame = _compute_price_and_benchmark_features(
        target_bars=clean_bars,
        benchmark_bars=benchmark_bars,
        config=cfg,
    )

    bar_as_of = price_frame["ts"] + pd.Timedelta(minutes=cfg.bar_duration_minutes)

    sent_frame = _compute_batch_sentiment_features(
        bar_as_of=bar_as_of,
        sentiment_df=sentiment_df,
        config=cfg,
    )
    social_frame = _compute_social_features_at_timestamps(
        bar_as_of=bar_as_of,
        social_df=social_df,
        config=cfg,
    )
    dossier_frame = _compute_batch_dossier_features(
        bar_as_of=bar_as_of,
        dossiers_df=dossiers_df,
        config=cfg,
    )
    label_frame = compute_3class_targets(
        bars_df=clean_bars,
        atr_14_pct=price_frame["atr_14_pct"],
        config=cfg,
    )

    combined = pd.concat(
        [
            price_frame,
            sent_frame,
            social_frame,
            dossier_frame,
            label_frame,
        ],
        axis=1,
    )

    # Drop initial indicator warm-up rows.
    if cfg.min_warmup_bars > 0 and len(combined) > cfg.min_warmup_bars:
        combined = combined.iloc[cfg.min_warmup_bars :].copy()

    if drop_unlabeled:
        combined = combined.loc[combined["target"].notna()].copy()
        combined["target"] = combined["target"].astype(np.int64)

    feature_cols = get_feature_columns(cfg)
    meta_cols = ["ts", "fwd_ret_5m", "dead_zone", "target"]
    return combined[meta_cols + feature_cols].reset_index(drop=True)


# ----------------------------------------------------------------------
# Quick Local Parity & Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(7)
    cfg = FeatureConfig()

    # Build 120 synthetic 5m bars (~10 hours of continuous bars) for target, SPY, QQQ.
    n_bars = 120
    start_dt = datetime(2026, 12, 14, 14, 30, tzinfo=timezone.utc)
    ts_list = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]

    def _make_bars(sym: str, base_px: float, drift: float = 0.0) -> pd.DataFrame:
        rets = rng.normal(drift, 0.0025, size=n_bars)
        closes = base_px * np.exp(np.cumsum(rets))
        opens = np.concatenate([[base_px], closes[:-1]])
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0002, 0.002, size=n_bars))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0002, 0.002, size=n_bars))
        vols = rng.integers(50_000, 450_000, size=n_bars).astype(float)
        vwaps = (highs + lows + closes) / 3.0
        return pd.DataFrame(
            {
                "symbol": sym,
                "ts": ts_list,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": vols,
                "vwap": vwaps,
            }
        )

    nvda_bars = _make_bars("NVDA", 140.0)
    spy_bars = _make_bars("SPY", 600.0)
    qqq_bars = _make_bars("QQQ", 515.0)

    news_df = pd.DataFrame(
        [
            {
                "published_at": ts_list[40] + timedelta(minutes=2),
                "polarity": 0.78,
            },
            {
                "published_at": ts_list[95] + timedelta(minutes=1),
                "polarity": -0.62,
            },
            {
                "published_at": ts_list[115] + timedelta(minutes=3),
                "polarity": 0.85,
            },
        ]
    )
    social_df = pd.DataFrame(
        [
            {"ts": ts_list[30], "source": "apewisdom_reddit", "mentions": 45, "rank": 12},
            {"ts": ts_list[70], "source": "apewisdom_reddit", "mentions": 62, "rank": 8},
            {"ts": ts_list[110], "source": "apewisdom_reddit", "mentions": 130, "rank": 3},
        ]
    )
    dossiers_df = pd.DataFrame(
        [
            {"generated_at": ts_list[20], "macro_bias": 0.25},
            {"generated_at": ts_list[100], "macro_bias": 0.55},
        ]
    )

    # 1. Batch training dataset
    train_df = build_training_dataset(
        target_bars=nvda_bars,
        benchmark_bars={"SPY": spy_bars, "QQQ": qqq_bars},
        sentiment_df=news_df,
        social_df=social_df,
        dossiers_df=dossiers_df,
        config=cfg,
        drop_unlabeled=False,
    )

    # 2. Live single-row calculation on the final bar
    last_bar_ts = ts_list[-1]
    as_of_last = last_bar_ts + timedelta(minutes=5)
    live_sent = compute_decayed_sentiment_features(
        events_df=news_df,
        as_of=as_of_last,
        half_lives_minutes=cfg.half_lives_minutes,
        volume_window_minutes=cfg.sentiment_volume_window_minutes,
    )
    live_row = build_live_feature_row(
        target_bars=nvda_bars,
        benchmark_bars={"SPY": spy_bars, "QQQ": qqq_bars},
        sentiment_feats=live_sent,
        social_df=social_df,
        dossier={"generated_at": ts_list[100], "macro_bias": 0.55},
        as_of=as_of_last,
        config=cfg,
    )

    # 3. Verify strict training-serving parity across every feature column
    feat_cols = get_feature_columns(cfg)
    batch_last = train_df.iloc[-1]
    mismatches = []
    for col in feat_cols:
        b_val = float(batch_last[col])
        l_val = float(live_row[col])
        if not np.isclose(b_val, l_val, rtol=1e-6, atol=1e-8, equal_nan=True):
            mismatches.append((col, b_val, l_val))

    print(f"Total canonical features: {len(feat_cols)}")
    print("Target distribution:\n", train_df["target"].value_counts(dropna=False))
    if mismatches:
        raise AssertionError(f"Training-serving skew detected: {mismatches}")
    print("PASS: 100% exact numerical parity between batch training and live inference.")