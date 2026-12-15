"""Alpaca + Finnhub backfill and purged walk-forward trainer for HybridSSMClassifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from alpaca.data.enums import DataFeed
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from dotenv import load_dotenv
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from data.storage import StorageManager
from engines.sentiment_scorer import SentimentScorer, SentimentScorerConfig
from models.hybrid_ssm import HybridSSMClassifier, HybridSSMConfig
from pipeline.feature_builder import (
    FeatureConfig,
    build_training_dataset,
    get_feature_columns,
)

logger = logging.getLogger(__name__)

# Liquid cross-sectional US equity pool for training a generalizable System 1 model
DEFAULT_LIQUID_POOL: tuple[str, ...] = (
    "NVDA", "AAPL", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "AVGO", "NFLX", "JPM", "BAC", "XOM", "UNH", "LLY", "COST",
    "ORCL", "CRM", "QCOM", "PLTR",
)

CLASS_MAPPING = {0: "DOWN", 1: "FLAT", 2: "UP"}
CANONICAL_CLASSES = (0, 1, 2)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _stable_id(*parts: str) -> str:
    """Matches `data/text_feeds.py` deterministic IDs so backfill & live never duplicate."""
    raw = "|".join(p.strip().lower() for p in parts if p)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_alpaca_feed(raw: str) -> DataFeed:
    key = raw.strip().upper()
    return {
        "IEX": DataFeed.IEX,
        "SIP": DataFeed.SIP,
        "DELAYED_SIP": getattr(DataFeed, "DELAYED_SIP", DataFeed.IEX),
    }.get(key, DataFeed.IEX)


@dataclass(slots=True)
class SSMTrainConfig:
    """Training, walk-forward validation, and architecture settings."""

    duckdb_path: Path = Path("data/store/market_state.duckdb")
    lancedb_dir: Path = Path("data/store/lancedb")
    model_dir: Path = Path("models")
    benchmark_symbols: tuple[str, ...] = ("SPY", "QQQ")

    # Sequence & Architecture
    seq_len: int = 64
    d_model: int = 128
    n_heads: int = 4
    d_state: int = 32
    d_conv: int = 4
    ssm_expand: int = 2
    ffn_mult: float = 2.0
    block_pattern: tuple[str, ...] = ("ssm", "ssm", "attn", "ssm")
    dropout: float = 0.18
    input_dropout: float = 0.12

    # Optimization (tuned for RTX 5060 Ti 16GB)
    epochs: int = 16
    patience: int = 4
    batch_size: int = 256
    lr: float = 8e-4
    min_lr: float = 2e-5
    weight_decay: float = 2e-2
    grad_clip: float = 1.0
    label_smoothing: float = 0.02
    clip_feature_z: float = 8.0
    device: str = "auto"

    # Purged chronological walk-forward layout
    n_splits: int = 4
    min_train_fraction: float = 0.50
    calibration_fraction: float = 0.12
    embargo_minutes: int = 120             # 2-hour purge gap across split boundaries
    min_fold_samples: int = 300

    # Confidence gate thresholds (mirrors engines/predictor.py)
    moderate_confidence_threshold: float = 0.52
    high_confidence_threshold: float = 0.60
    min_directional_margin: float = 0.04
    random_state: int = 42


# ----------------------------------------------------------------------
# 1. Free Historical Backfill (Alpaca 5m Bars + Finnhub News -> DuckDB)
# ----------------------------------------------------------------------


def backfill_alpaca_history(
    storage: StorageManager,
    symbols: Sequence[str],
    alpaca_api_key: str,
    alpaca_secret_key: str,
    days: int = 365,
    feed: DataFeed = DataFeed.IEX,
    chunk_days: int = 45,
) -> int:
    """Download multi-ticker historical 5m bars from Alpaca REST into DuckDB."""
    if not alpaca_api_key or not alpaca_secret_key:
        raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required for Alpaca backfill.")

    client = StockHistoricalDataClient(
        api_key=alpaca_api_key,
        secret_key=alpaca_secret_key,
    )
    all_syms = sorted({s.upper() for s in symbols})
    end_dt = _utc_now()
    start_dt = end_dt - timedelta(days=int(days))
    total_written = 0

    logger.info(
        "Starting Alpaca 5m backfill (%s feed) for %d symbols (%s -> %s)...",
        feed.value,
        len(all_syms),
        start_dt.date().isoformat(),
        end_dt.date().isoformat(),
    )

    # Batch 5 symbols per request in 45-day windows to keep payloads fast & reliable.
    batch_size = 5
    for b_start in range(0, len(all_syms), batch_size):
        sym_batch = all_syms[b_start : b_start + batch_size]
        cursor = start_dt

        while cursor < end_dt:
            chunk_end = min(cursor + timedelta(days=chunk_days), end_dt)
            req = StockBarsRequest(
                symbol_or_symbols=sym_batch,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=cursor,
                end=chunk_end,
                feed=feed,
            )

            for attempt in range(1, 4):
                try:
                    barset = client.get_stock_bars(req)
                    raw_df = barset.df
                    if raw_df is not None and not raw_df.empty:
                        df = raw_df.reset_index().rename(columns={"timestamp": "ts"})
                        df["symbol"] = df["symbol"].astype(str).str.upper()
                        df["ts"] = pd.to_datetime(df["ts"], utc=True)
                        written = storage.upsert_bars_5m(df)
                        total_written += written
                        logger.info(
                            "Alpaca %s [%s..%s]: persisted %d bars",
                            ",".join(sym_batch),
                            cursor.date().isoformat(),
                            chunk_end.date().isoformat(),
                            written,
                        )
                    break
                except Exception as exc:
                    if attempt == 3:
                        logger.error(
                            "Alpaca chunk failed for %s [%s..%s]: %s",
                            sym_batch,
                            cursor.date().isoformat(),
                            chunk_end.date().isoformat(),
                            exc,
                        )
                    else:
                        time.sleep(2.0 * attempt)

            cursor = chunk_end
            time.sleep(0.35)

    logger.info("Alpaca historical backfill complete (%d total 5m bar rows upserted).", total_written)
    return total_written


def _load_existing_event_ids(storage: StorageManager, symbols: Sequence[str]) -> set[str]:
    """Fetch existing sentiment event_ids so reruns skip already-scored headlines."""
    cur = storage._get_cursor()
    syms = [s.upper() for s in symbols]
    if not syms:
        return set()
    placeholders = ", ".join("?" for _ in syms)
    rows = cur.execute(
        f"SELECT event_id FROM sentiment_events WHERE symbol IN ({placeholders})",
        syms,
    ).fetchall()
    return {str(r[0]) for r in rows}


def backfill_finnhub_news_and_score(
    storage: StorageManager,
    symbols: Sequence[str],
    finnhub_api_key: str,
    days: int = 365,
    chunk_days: int = 10,
    calls_per_minute: int = 54,
    sentiment_device: str = "auto",
    score_batch_size: int = 64,
) -> int:
    """Pull up to 1 year of Finnhub company news and score in GPU batches with ModernBERT.

    Unloads SentimentScorer from VRAM when finished so PyTorch SSM training gets full GPU memory.
    """
    if not finnhub_api_key:
        logger.warning("FINNHUB_API_KEY not set; skipping historical news backfill.")
        return 0

    target_syms = sorted({s.upper() for s in symbols})
    capped_days = min(int(days), 365)  # Finnhub free tier historical window maxes at 1 year
    end_d = _utc_now().date()
    start_d = end_d - timedelta(days=capped_days)
    min_interval = 60.0 / max(1, calls_per_minute)

    seen_ids = _load_existing_event_ids(storage, target_syms)
    logger.info(
        "Starting Finnhub news backfill for %d symbols (%s -> %s, %d-day chunks, %d already stored)...",
        len(target_syms),
        start_d.isoformat(),
        end_d.isoformat(),
        chunk_days,
        len(seen_ids),
    )

    pending_articles: list[dict[str, Any]] = []
    last_req_mono = 0.0

    with httpx.Client(timeout=httpx.Timeout(20.0, connect=10.0)) as client:
        for sym in target_syms:
            cursor = start_d
            sym_new = 0
            while cursor <= end_d:
                chunk_end = min(cursor + timedelta(days=chunk_days - 1), end_d)

                elapsed = time.monotonic() - last_req_mono
                if last_req_mono > 0 and elapsed < min_interval:
                    time.sleep(min_interval - elapsed)

                payload: list[dict[str, Any]] = []
                for attempt in range(1, 4):
                    try:
                        resp = client.get(
                            "https://finnhub.io/api/v1/company-news",
                            params={
                                "symbol": sym,
                                "from": cursor.isoformat(),
                                "to": chunk_end.isoformat(),
                                "token": finnhub_api_key,
                            },
                        )
                        last_req_mono = time.monotonic()
                        if resp.status_code == 429:
                            wait_s = 12.0 * attempt
                            logger.warning("Finnhub 429 rate limit; sleeping %.0fs...", wait_s)
                            time.sleep(wait_s)
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        if isinstance(data, list):
                            payload = data
                        break
                    except Exception as exc:
                        logger.warning(
                            "Finnhub error %s [%s..%s] (attempt %d/3): %s",
                            sym,
                            cursor.isoformat(),
                            chunk_end.isoformat(),
                            attempt,
                            exc,
                        )
                        time.sleep(3.0 * attempt)

                for art in payload:
                    headline = _clean_whitespace(str(art.get("headline", "")))
                    unix_ts = art.get("datetime")
                    if not headline or not unix_ts:
                        continue
                    event_id = _stable_id("finnhub", sym, str(art.get("id") or headline))
                    if event_id in seen_ids:
                        continue
                    seen_ids.add(event_id)
                    sym_new += 1

                    pending_articles.append(
                        {
                            "event_id": event_id,
                            "symbol": sym,
                            "source": f"finnhub:{art.get('source') or 'wire'}",
                            "published_at": datetime.fromtimestamp(float(unix_ts), tz=timezone.utc),
                            "headline": headline,
                            "summary": _clean_whitespace(str(art.get("summary") or "")),
                            "url": str(art.get("url") or ""),
                        }
                    )

                cursor = chunk_end + timedelta(days=1)

            logger.info("Finnhub %s: queued %d new historical headlines.", sym, sym_new)

    if not pending_articles:
        logger.info("No new historical Finnhub headlines to score.")
        return 0

    logger.info(
        "Scoring %d historical headlines with FinSense-ModernBERT (batch_size=%d)...",
        len(pending_articles),
        score_batch_size,
    )
    scorer = SentimentScorer(
        storage=storage,
        config=SentimentScorerConfig(
            device=sentiment_device,
            batch_size=score_batch_size,
        ),
    )
    total_stored = 0
    try:
        # Score & flush in chunks of 1,000 headlines to keep progress persistent on disk.
        flush_size = 1000
        for start in range(0, len(pending_articles), flush_size):
            batch = pending_articles[start : start + flush_size]
            texts = [
                f"{item['headline']}. {item['summary'][:240]}"
                if item.get("summary") and item["summary"].lower() != item["headline"].lower()
                else item["headline"]
                for item in batch
            ]
            scores = scorer.score_texts(texts)
            now = _utc_now()
            rows = [
                {
                    "event_id": item["event_id"],
                    "symbol": item["symbol"],
                    "source": item["source"],
                    "published_at": item["published_at"],
                    "ingested_at": now,
                    "headline": item["headline"],
                    "url": item.get("url"),
                    "p_pos": sc["p_pos"],
                    "p_neg": sc["p_neg"],
                    "p_neu": sc["p_neu"],
                    "polarity": sc["polarity"],
                }
                for item, sc in zip(batch, scores)
            ]
            total_stored += storage.upsert_sentiment_events(rows)
            logger.info("Scored & stored %d / %d headlines...", total_stored, len(pending_articles))
    finally:
        scorer.unload()
        del scorer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return total_stored


# ----------------------------------------------------------------------
# 2. Multi-Ticker Dataset Loading & Compact 2D Window Indexing
# ----------------------------------------------------------------------


def _load_auxiliary_tables(
    storage: StorageManager,
    symbol: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sym = symbol.upper()
    cur = storage._get_cursor()

    sent_df = cur.execute(
        """
        SELECT event_id, symbol, source, published_at, headline,
               p_pos, p_neg, p_neu, polarity
        FROM sentiment_events
        WHERE symbol = ?
        ORDER BY published_at ASC
        """,
        [sym],
    ).df()
    social_df = cur.execute(
        """
        SELECT symbol, ts, source, mentions, rank, upvotes
        FROM social_metrics
        WHERE symbol = ?
        ORDER BY ts ASC
        """,
        [sym],
    ).df()
    dossiers_df = cur.execute(
        """
        SELECT symbol, generated_at, macro_bias
        FROM dossier_snapshots
        WHERE symbol = ?
        ORDER BY generated_at ASC
        """,
        [sym],
    ).df()
    return sent_df, social_df, dossiers_df


@dataclass
class _SymbolRawBlock:
    """Holds one symbol's unscaled feature matrix and aligned labels/timestamps."""

    symbol: str
    raw_features: np.ndarray     # (T, F) float64 with NaNs preserved until fold scaling
    targets: np.ndarray          # (T,) int64 in {0, 1, 2} -> {DOWN, FLAT, UP}
    fwd_ret: np.ndarray          # (T,) float64
    ts_ns: np.ndarray            # (T,) int64 UTC nanoseconds


def load_multi_ticker_blocks(
    storage: StorageManager,
    symbols: Sequence[str],
    feature_config: FeatureConfig,
    seq_len: int,
) -> list[_SymbolRawBlock]:
    """Load and featurize all available tickers from DuckDB into compact per-symbol arrays."""
    feat_cols = get_feature_columns(feature_config)

    bench_bars: dict[str, pd.DataFrame] = {}
    for bench in feature_config.benchmark_symbols:
        b_sym = bench.upper()
        b_df = storage.get_bars_range(b_sym)
        if b_df.empty:
            logger.warning("Benchmark %s has 0 bars in DuckDB.", b_sym)
        bench_bars[b_sym] = b_df

    blocks: list[_SymbolRawBlock] = []
    for sym in sorted({s.upper() for s in symbols}):
        bars = storage.get_bars_range(sym)
        if len(bars) < seq_len + feature_config.min_warmup_bars + 20:
            logger.warning("Skipping %s: only %d 5m bars in DuckDB.", sym, len(bars))
            continue

        sent_df, social_df, dossiers_df = _load_auxiliary_tables(storage, sym)
        ds = build_training_dataset(
            target_bars=bars,
            benchmark_bars={k: v for k, v in bench_bars.items() if k != sym},
            sentiment_df=sent_df,
            social_df=social_df,
            dossiers_df=dossiers_df,
            config=feature_config,
            drop_unlabeled=True,
        )
        if len(ds) < seq_len + 10:
            logger.warning("Skipping %s: only %d labeled rows after warm-up.", sym, len(ds))
            continue

        raw_mat = ds[feat_cols].to_numpy(dtype=np.float64)
        raw_mat = np.where(np.isfinite(raw_mat), raw_mat, np.nan)
        # Map {-1, 0, 1} -> {0, 1, 2} matching HybridSSMClassifier logits [DOWN, FLAT, UP]
        targets = ds["target"].to_numpy(dtype=np.int64) + 1
        fwd_ret = ds["fwd_ret_5m"].to_numpy(dtype=np.float64)
        ts_ns = pd.to_datetime(ds["ts"], utc=True).astype("int64").to_numpy(dtype=np.int64)

        blocks.append(
            _SymbolRawBlock(
                symbol=sym,
                raw_features=raw_mat,
                targets=targets,
                fwd_ret=fwd_ret,
                ts_ns=ts_ns,
            )
        )
        logger.info(
            "Loaded %s | %d rows (%s -> %s) | headlines=%d",
            sym,
            len(ds),
            ds["ts"].min().strftime("%Y-%m-%d"),
            ds["ts"].max().strftime("%Y-%m-%d"),
            len(sent_df),
        )

    if not blocks:
        raise ValueError(
            "No symbols had sufficient 5m bar history in DuckDB. "
            "Run with `--backfill-days 365` to download Alpaca + Finnhub history first."
        )
    return blocks


def _compute_train_scaler(
    blocks: Sequence[_SymbolRawBlock],
    train_end_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free per-feature mean and std strictly on rows with `ts <= train_end_ns`."""
    slices = []
    for blk in blocks:
        mask = blk.ts_ns <= train_end_ns
        if mask.any():
            slices.append(blk.raw_features[mask])
    if not slices:
        raise ValueError("No training rows found before `train_end_ns` for scaler fitting.")

    stacked = np.vstack(slices)
    means = np.nanmean(stacked, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    stds = np.nanstd(stacked, axis=0)
    stds = np.where(np.isfinite(stds) & (stds > 1e-6), stds, 1.0)
    return means.astype(np.float64), stds.astype(np.float64)


def _standardize_blocks(
    blocks: Sequence[_SymbolRawBlock],
    means: np.ndarray,
    stds: np.ndarray,
    clip_z: float,
) -> list[torch.Tensor]:
    """Return compact 2D float32 tensors `(T_sym, F)` per symbol (~85 MB for 20 stocks)."""
    tensors: list[torch.Tensor] = []
    for blk in blocks:
        raw = blk.raw_features
        nan_mask = np.isnan(raw)
        filled = np.where(nan_mask, means[None, :], raw) if nan_mask.any() else raw
        normed = np.clip((filled - means[None, :]) / stds[None, :], -clip_z, clip_z)
        tensors.append(torch.from_numpy(normed.astype(np.float32)))
    return tensors


class _IndexedWindowBatcher:
    """Zero-copy vectorized batch generator over compact 2D per-symbol tensors.

    Avoids materializing multi-GB 3D arrays and avoids Windows DataLoader spawn overhead.
    """

    def __init__(
        self,
        scaled_tensors: Sequence[torch.Tensor],
        sym_ids: np.ndarray,
        end_positions: np.ndarray,
        targets: np.ndarray,
        seq_len: int,
        batch_size: int,
        shuffle: bool,
        seed: int = 42,
    ) -> None:
        self.tensors = scaled_tensors
        self.sym_ids = sym_ids
        self.end_positions = end_positions
        self.targets = targets
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.n_samples = len(targets)
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = (
            self._rng.permutation(self.n_samples)
            if self.shuffle
            else np.arange(self.n_samples, dtype=np.int64)
        )
        L = self.seq_len
        n_feat = self.tensors[0].shape[1]

        for start in range(0, self.n_samples, self.batch_size):
            idx = order[start : start + self.batch_size]
            bsz = len(idx)
            s_arr = self.sym_ids[idx]
            p_arr = self.end_positions[idx]
            y_batch = torch.from_numpy(self.targets[idx])

            x_batch = torch.empty((bsz, L, n_feat), dtype=torch.float32)
            # Gather contiguous slices directly from each symbol's 2D tensor
            for i in range(bsz):
                end_p = int(p_arr[i])
                x_batch[i] = self.tensors[int(s_arr[i])][end_p - L + 1 : end_p + 1]

            yield x_batch, y_batch


def _collect_window_index(
    blocks: Sequence[_SymbolRawBlock],
    seq_len: int,
    start_ns: Optional[int] = None,
    end_ns: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(sym_ids, end_positions, targets, fwd_rets)` for valid windows in `[start_ns, end_ns]`."""
    sym_parts, pos_parts, y_parts, ret_parts = [], [], [], []
    for sym_i, blk in enumerate(blocks):
        t_len = len(blk.targets)
        if t_len < seq_len:
            continue
        pos = np.arange(seq_len - 1, t_len, dtype=np.int64)
        ts_slice = blk.ts_ns[pos]

        mask = np.ones(len(pos), dtype=bool)
        if start_ns is not None:
            mask &= ts_slice >= start_ns
        if end_ns is not None:
            mask &= ts_slice <= end_ns

        if mask.any():
            valid_pos = pos[mask]
            sym_parts.append(np.full(len(valid_pos), sym_i, dtype=np.int32))
            pos_parts.append(valid_pos)
            y_parts.append(blk.targets[valid_pos])
            ret_parts.append(blk.fwd_ret[valid_pos])

    if not sym_parts:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.concatenate(sym_parts),
        np.concatenate(pos_parts),
        np.concatenate(y_parts),
        np.concatenate(ret_parts),
    )


# ----------------------------------------------------------------------
# 3. PyTorch Training Loop, Temperature Scaling & Calibration Metrics
# ----------------------------------------------------------------------


def _resolve_device(requested: str) -> torch.device:
    req = requested.lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; training on CPU.")
        return torch.device("cpu")
    return torch.device(req)


@torch.no_grad()
def _collect_logits(
    model: nn.Module,
    batcher: _IndexedWindowBatcher,
    device: torch.device,
    use_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logit_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for x_b, y_b in batcher:
        x_b = x_b.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x_b)
        logit_parts.append(logits.float().cpu())
        target_parts.append(y_b.long())
    return torch.cat(logit_parts, dim=0), torch.cat(target_parts, dim=0)


def _fit_temperature(cal_logits: torch.Tensor, cal_targets: torch.Tensor) -> float:
    """Optimize scalar temperature `T` on calibration logits to minimize NLL."""
    logits_normal = cal_logits.detach().clone()
    targets_normal = cal_targets.detach().clone()

    log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits_normal / temp, targets_normal)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).clamp(0.25, 5.0).item())


def _train_single_model(
    model_cfg: HybridSSMConfig,
    train_batcher: _IndexedWindowBatcher,
    cal_batcher: _IndexedWindowBatcher,
    train_cfg: SSMTrainConfig,
    device: torch.device,
    seed: int,
) -> tuple[HybridSSMClassifier, float, int]:
    """Train HybridSSMClassifier with AdamW + CosineAnnealing + early stopping + Temp Scaling."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = HybridSSMClassifier(model_cfg).to(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    # Do not apply weight decay to norms, biases, or SSM decay/step parameters
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name or "A_log" in name or name.endswith(".D"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": train_cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=train_cfg.lr,
        betas=(0.9, 0.95),
    )
    total_steps = max(1, train_cfg.epochs * len(train_batcher))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=train_cfg.min_lr,
    )

    best_val_loss = float("inf")
    best_state: Optional[dict[str, torch.Tensor]] = None
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x_b, y_b in train_batcher:
            x_b = x_b.to(device, non_blocking=True)
            y_b = y_b.to(device, non_blocking=True).long()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x_b)
                loss = F.cross_entropy(
                    logits,
                    y_b,
                    label_smoothing=train_cfg.label_smoothing,
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            bs = len(y_b)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)
        cal_logits, cal_targets = _collect_logits(model, cal_batcher, device, use_bf16)
        val_loss = float(F.cross_entropy(cal_logits, cal_targets).item())

        logger.debug(
            "Epoch %02d/%02d | train_loss=%.4f | cal_nll=%.4f | lr=%.2e",
            epoch,
            train_cfg.epochs,
            train_loss,
            val_loss,
            scheduler.get_last_lr()[0],
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= train_cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    cal_logits, cal_targets = _collect_logits(model, cal_batcher, device, use_bf16)
    temperature = _fit_temperature(cal_logits, cal_targets)
    return model, temperature, best_epoch


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        mask = (
            (confidences >= edges[i]) & (confidences <= edges[i + 1])
            if i == n_bins - 1
            else (confidences >= edges[i]) & (confidences < edges[i + 1])
        )
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(accs[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def _evaluate_probabilities(
    y_true: np.ndarray,
    probs: np.ndarray,
    fwd_ret: np.ndarray,
    cfg: SSMTrainConfig,
    train_priors: np.ndarray,
) -> dict[str, Any]:
    """Evaluate calibrated 3-class probabilities `[DOWN=0, FLAT=1, UP=2]`."""
    p_down, p_flat, p_up = probs[:, 0], probs[:, 1], probs[:, 2]

    ll = float(log_loss(y_true, probs, labels=list(CANONICAL_CLASSES)))
    ll_base = float(log_loss(y_true, np.tile(train_priors, (len(y_true), 1)), labels=list(CANONICAL_CLASSES)))
    onehot = np.eye(3, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    ece = _compute_ece(y_true, probs)

    raw_pred = np.argmax(probs, axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, raw_pred))
    macro_f1 = float(f1_score(y_true, raw_pred, average="macro", zero_division=0))

    best_dir_p = np.maximum(p_up, p_down)
    best_dir_cls = np.where(p_up >= p_down, 2, 0)     # 2=UP, 0=DOWN
    best_dir_sign = np.where(p_up >= p_down, 1.0, -1.0)
    margin = np.abs(p_up - p_down)

    is_act = (
        (best_dir_p > p_flat)
        & (best_dir_p >= cfg.moderate_confidence_threshold)
        & (margin >= cfg.min_directional_margin)
    )
    is_high = is_act & (best_dir_p >= cfg.high_confidence_threshold)
    is_mod = is_act & (~is_high)

    def _tier(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        cov = float(cnt / len(y_true)) if len(y_true) else 0.0
        if cnt == 0:
            return {
                "count": 0,
                "coverage_pct": 0.0,
                "exact_class_hit_rate": None,
                "directional_sign_hit_rate": None,
                "mean_signed_5m_bps": None,
            }
        signed = best_dir_sign[mask] * fwd_ret[mask]
        return {
            "count": cnt,
            "coverage_pct": round(cov * 100.0, 2),
            "exact_class_hit_rate": round(float(np.mean(best_dir_cls[mask] == y_true[mask])), 4),
            "directional_sign_hit_rate": round(float(np.mean(signed > 0.0)), 4),
            "mean_signed_5m_bps": round(float(np.nanmean(signed) * 10_000.0), 2),
        }

    return {
        "rows": int(len(y_true)),
        "log_loss": round(ll, 5),
        "baseline_log_loss": round(ll_base, 5),
        "log_loss_skill": round(1.0 - (ll / ll_base), 5) if ll_base > 0 else 0.0,
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "tier_moderate": _tier(is_mod),
        "tier_high": _tier(is_high),
        "tier_all_actionable": _tier(is_act),
    }


# ----------------------------------------------------------------------
# 4. Purged Walk-Forward Validation + Production Checkpoint Export
# ----------------------------------------------------------------------


def train_and_save_ssm(
    blocks: Sequence[_SymbolRawBlock],
    artifact_name: str,
    feature_config: FeatureConfig,
    train_cfg: SSMTrainConfig,
) -> tuple[Path, dict[str, Any]]:
    """Run timestamp-aligned purged walk-forward validation and export `.pt` checkpoint."""
    started = time.perf_counter()
    device = _resolve_device(train_cfg.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    feature_cols = get_feature_columns(feature_config)

    model_cfg = HybridSSMConfig(
        n_features=len(feature_cols),
        num_classes=3,
        d_model=train_cfg.d_model,
        n_heads=train_cfg.n_heads,
        d_state=train_cfg.d_state,
        d_conv=train_cfg.d_conv,
        ssm_expand=train_cfg.ssm_expand,
        ffn_mult=train_cfg.ffn_mult,
        block_pattern=train_cfg.block_pattern,
        dropout=train_cfg.dropout,
        input_dropout=train_cfg.input_dropout,
        max_seq_len=max(256, train_cfg.seq_len * 2),
    )

    # Pool all valid window timestamps across tickers to compute chronological split boundaries.
    all_ts = np.sort(
        np.concatenate(
            [blk.ts_ns[train_cfg.seq_len - 1 :] for blk in blocks if len(blk.ts_ns) >= train_cfg.seq_len]
        )
    )
    if len(all_ts) < train_cfg.min_fold_samples * 3:
        raise ValueError(f"Not enough sequence windows ({len(all_ts)}) to run walk-forward training.")

    embargo_ns = int(train_cfg.embargo_minutes * 60 * 1_000_000_000)
    logger.info(
        "Training HybridSSM '%s' on %s (bf16=%s) | symbols=%d | windows=%d | seq_len=%d | params~%s",
        artifact_name,
        device,
        use_bf16,
        len(blocks),
        len(all_ts),
        train_cfg.seq_len,
        f"{HybridSSMClassifier(model_cfg).count_parameters():,}",
    )

    # --- Phase A: Calendar-Aligned Purged Walk-Forward Validation ---
    fold_reports: list[dict[str, Any]] = []
    oos_y_parts: list[np.ndarray] = []
    oos_prob_parts: list[np.ndarray] = []
    oos_ret_parts: list[np.ndarray] = []
    oos_priors_parts: list[np.ndarray] = []

    test_quantiles = np.linspace(train_cfg.min_train_fraction, 1.0, train_cfg.n_splits + 1)

    for fold_idx in range(train_cfg.n_splits):
        q_start = float(test_quantiles[fold_idx])
        q_end = float(test_quantiles[fold_idx + 1])

        test_start_ns = int(np.quantile(all_ts, q_start))
        test_end_ns = int(all_ts[-1]) if fold_idx == train_cfg.n_splits - 1 else int(np.quantile(all_ts, q_end))

        cal_end_ns = test_start_ns - embargo_ns
        pre_ts = all_ts[all_ts <= cal_end_ns]
        if len(pre_ts) < train_cfg.min_fold_samples * 2:
            continue

        cal_start_ns = int(np.quantile(pre_ts, 1.0 - train_cfg.calibration_fraction))
        train_end_ns = cal_start_ns - embargo_ns

        tr_s, tr_p, tr_y, _ = _collect_window_index(blocks, train_cfg.seq_len, end_ns=train_end_ns)
        ca_s, ca_p, ca_y, _ = _collect_window_index(blocks, train_cfg.seq_len, start_ns=cal_start_ns, end_ns=cal_end_ns)
        te_s, te_p, te_y, te_ret = _collect_window_index(blocks, train_cfg.seq_len, start_ns=test_start_ns, end_ns=test_end_ns)

        if (
            len(tr_y) < train_cfg.min_fold_samples
            or len(ca_y) < 100
            or len(te_y) < 100
            or len(np.unique(tr_y)) < 3
            or len(np.unique(ca_y)) < 3
        ):
            logger.warning("Skipping fold %d (insufficient samples or missing class).", fold_idx + 1)
            continue

        means, stds = _compute_train_scaler(blocks, train_end_ns=train_end_ns)
        scaled = _standardize_blocks(blocks, means, stds, clip_z=train_cfg.clip_feature_z)

        tr_batcher = _IndexedWindowBatcher(
            scaled, tr_s, tr_p, tr_y, train_cfg.seq_len, train_cfg.batch_size, shuffle=True,
            seed=train_cfg.random_state + fold_idx,
        )
        ca_batcher = _IndexedWindowBatcher(
            scaled, ca_s, ca_p, ca_y, train_cfg.seq_len, train_cfg.batch_size * 2, shuffle=False,
        )
        te_batcher = _IndexedWindowBatcher(
            scaled, te_s, te_p, te_y, train_cfg.seq_len, train_cfg.batch_size * 2, shuffle=False,
        )

        fold_model, temp, best_ep = _train_single_model(
            model_cfg=model_cfg,
            train_batcher=tr_batcher,
            cal_batcher=ca_batcher,
            train_cfg=train_cfg,
            device=device,
            seed=train_cfg.random_state + fold_idx,
        )

        te_logits, _ = _collect_logits(fold_model, te_batcher, device, use_bf16)
        te_probs = torch.softmax(te_logits / temp, dim=-1).numpy()

        tr_priors = np.array([np.mean(tr_y == c) for c in CANONICAL_CLASSES], dtype=np.float64)
        metrics = _evaluate_probabilities(te_y, te_probs, te_ret, train_cfg, tr_priors)
        metrics["fold"] = fold_idx + 1
        metrics["best_epoch"] = best_ep
        metrics["temperature"] = round(temp, 4)
        metrics["test_start"] = pd.Timestamp(test_start_ns, unit="ns", tz="UTC").isoformat()
        metrics["test_end"] = pd.Timestamp(test_end_ns, unit="ns", tz="UTC").isoformat()
        fold_reports.append(metrics)

        oos_y_parts.append(te_y)
        oos_prob_parts.append(te_probs)
        oos_ret_parts.append(te_ret)
        oos_priors_parts.append(np.tile(tr_priors, (len(te_y), 1)))

        logger.info(
            "Fold %d/%d | ep=%d | T=%.3f | log_loss=%.4f (skill=%+.3f) | brier=%.4f | ECE=%.4f | "
            "HIGH=%d (hit=%s) | MOD=%d (hit=%s)",
            fold_idx + 1,
            train_cfg.n_splits,
            best_ep,
            temp,
            metrics["log_loss"],
            metrics["log_loss_skill"],
            metrics["brier_score"],
            metrics["ece"],
            metrics["tier_high"]["count"],
            metrics["tier_high"]["directional_sign_hit_rate"],
            metrics["tier_moderate"]["count"],
            metrics["tier_moderate"]["directional_sign_hit_rate"],
        )

    if not oos_y_parts:
        raise RuntimeError("No valid walk-forward folds completed.")

    all_oos_y = np.concatenate(oos_y_parts)
    all_oos_probs = np.vstack(oos_prob_parts)
    all_oos_ret = np.concatenate(oos_ret_parts)
    mean_priors = np.mean(np.vstack(oos_priors_parts), axis=0)
    aggregate_oos = _evaluate_probabilities(all_oos_y, all_oos_probs, all_oos_ret, train_cfg, mean_priors)

    # --- Phase B: Refit Final Production Model on Full History (Tail Calibration Split) ---
    final_cal_start_ns = int(np.quantile(all_ts, 1.0 - train_cfg.calibration_fraction))
    final_train_end_ns = final_cal_start_ns - embargo_ns

    tr_s, tr_p, tr_y, _ = _collect_window_index(blocks, train_cfg.seq_len, end_ns=final_train_end_ns)
    ca_s, ca_p, ca_y, _ = _collect_window_index(blocks, train_cfg.seq_len, start_ns=final_cal_start_ns)

    final_means, final_stds = _compute_train_scaler(blocks, train_end_ns=final_train_end_ns)
    final_scaled = _standardize_blocks(blocks, final_means, final_stds, clip_z=train_cfg.clip_feature_z)

    final_tr_batcher = _IndexedWindowBatcher(
        final_scaled, tr_s, tr_p, tr_y, train_cfg.seq_len, train_cfg.batch_size, shuffle=True,
        seed=train_cfg.random_state + 999,
    )
    final_ca_batcher = _IndexedWindowBatcher(
        final_scaled, ca_s, ca_p, ca_y, train_cfg.seq_len, train_cfg.batch_size * 2, shuffle=False,
    )

    logger.info(
        "Refitting production HybridSSM '%s' (train=%d windows, cal=%d windows)...",
        artifact_name,
        len(tr_y),
        len(ca_y),
    )
    final_model, final_temp, final_ep = _train_single_model(
        model_cfg=model_cfg,
        train_batcher=final_tr_batcher,
        cal_batcher=final_ca_batcher,
        train_cfg=train_cfg,
        device=device,
        seed=train_cfg.random_state + 999,
    )

    trained_at = _utc_now()
    version_tag = f"{artifact_name}_{trained_at.strftime('%Y%m%d_%H%M%S')}"
    elapsed_s = round(time.perf_counter() - started, 2)

    report = {
        "artifact_name": artifact_name,
        "model_version": version_tag,
        "trained_at": trained_at.isoformat(),
        "elapsed_seconds": elapsed_s,
        "symbols": [b.symbol for b in blocks],
        "total_windows": int(len(all_ts)),
        "param_count": final_model.count_parameters(),
        "seq_len": train_cfg.seq_len,
        "final_best_epoch": final_ep,
        "final_temperature": round(final_temp, 4),
        "aggregate_oos": aggregate_oos,
        "folds": fold_reports,
    }

    # --- Phase C: Atomic Checkpoint Save (Exact `engines/predictor.py` Contract) ---
    model_dir = Path(train_cfg.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / f"{artifact_name}.pt"
    tmp_path = model_dir / f".{artifact_name}.pt.tmp"

    checkpoint = {
        "model_config": model_cfg.to_dict(),
        "model_state_dict": {k: v.detach().cpu() for k, v in final_model.state_dict().items()},
        "feature_columns": feature_cols,
        "feature_means": final_means.tolist(),
        "feature_stds": final_stds.tolist(),
        "seq_len": int(train_cfg.seq_len),
        "temperature": float(final_temp),
        "class_mapping": CLASS_MAPPING,
        "model_version": version_tag,
        "trained_at": trained_at.isoformat(),
        "walk_forward_metrics": report,
    }
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, ckpt_path)

    metrics_path = model_dir / f"{artifact_name}_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info(
        "Saved SSM checkpoint -> %s (%.1fs) | OOS LogLoss=%.4f (skill=%+.3f) | Brier=%.4f | T=%.3f",
        ckpt_path,
        elapsed_s,
        aggregate_oos["log_loss"],
        aggregate_oos["log_loss_skill"],
        aggregate_oos["brier_score"],
        final_temp,
    )
    return ckpt_path, report


# ----------------------------------------------------------------------
# 5. Offline End-to-End Smoke Test (Verifies Training + Live Reload)
# ----------------------------------------------------------------------


def _run_synthetic_smoke_test() -> None:
    from engines.predictor import FiveMinutePredictor, PredictorConfig

    rng = np.random.default_rng(77)
    n_bars = 1400
    start_dt = datetime(2026, 8, 1, 13, 30, tzinfo=timezone.utc)
    ts_list = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]

    def _synth_bars(sym: str, base: float, signal: np.ndarray) -> pd.DataFrame:
        noise = rng.normal(0.0, 0.0022, size=n_bars)
        rets = np.concatenate([[0.0], 0.0015 * signal[:-1] + noise[1:]])
        closes = base * np.exp(np.cumsum(rets))
        opens = np.concatenate([[base], closes[:-1]])
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0002, 0.0016, size=n_bars))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0002, 0.0016, size=n_bars))
        vols = rng.integers(80_000, 500_000, size=n_bars).astype(float)
        return pd.DataFrame(
            {
                "symbol": sym,
                "ts": ts_list,
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": vols,
                "vwap": (highs + lows + closes) / 3.0,
            }
        )

    feat_cfg = FeatureConfig()
    spy_bars = _synth_bars("SPY", 600.0, np.zeros(n_bars))
    qqq_bars = _synth_bars("QQQ", 515.0, np.zeros(n_bars))

    blocks: list[_SymbolRawBlock] = []
    nvda_bars_ref: Optional[pd.DataFrame] = None
    feat_cols = get_feature_columns(feat_cfg)

    for sym, base in (("NVDA", 140.0), ("MSFT", 440.0), ("AAPL", 230.0)):
        sig = rng.choice([-1.0, 0.0, 1.0], size=n_bars, p=[0.2, 0.6, 0.2])
        bars = _synth_bars(sym, base, sig)
        if sym == "NVDA":
            nvda_bars_ref = bars
        news = pd.DataFrame(
            [
                {
                    "published_at": ts_list[i] + timedelta(minutes=2),
                    "polarity": float(np.clip(sig[i] * 0.85 + rng.normal(0, 0.1), -1.0, 1.0)),
                }
                for i in range(n_bars)
                if sig[i] != 0.0 and rng.random() < 0.4
            ]
        )
        ds = build_training_dataset(
            target_bars=bars,
            benchmark_bars={"SPY": spy_bars, "QQQ": qqq_bars},
            sentiment_df=news,
            config=feat_cfg,
            drop_unlabeled=True,
        )
        blocks.append(
            _SymbolRawBlock(
                symbol=sym,
                raw_features=ds[feat_cols].to_numpy(dtype=np.float64),
                targets=ds["target"].to_numpy(dtype=np.int64) + 1,
                fwd_ret=ds["fwd_ret_5m"].to_numpy(dtype=np.float64),
                ts_ns=pd.to_datetime(ds["ts"], utc=True).astype("int64").to_numpy(dtype=np.int64),
            )
        )

    test_dir = Path("data/store_smoke_test")
    t_cfg = SSMTrainConfig(
        model_dir=test_dir / "models",
        seq_len=32,
        d_model=64,
        n_heads=4,
        d_state=16,
        epochs=4,
        n_splits=2,
        embargo_minutes=60,
        min_fold_samples=150,
    )
    ckpt_path, report = train_and_save_ssm(
        blocks=blocks,
        artifact_name="global_ssm_5m",
        feature_config=feat_cfg,
        train_cfg=t_cfg,
    )
    print("\n--- Walk-Forward OOS Summary ---")
    print(json.dumps(report["aggregate_oos"], indent=2))

    # Verify live FiveMinutePredictor reloads and scores with `model_backend="ssm"`.
    with StorageManager(
        duckdb_path=test_dir / "ssm_reload.duckdb",
        lancedb_dir=test_dir / "ssm_reload_lancedb",
        embedding_dim=4,
    ) as store:
        assert nvda_bars_ref is not None
        store.upsert_bars_5m(nvda_bars_ref.tail(140))
        store.upsert_bars_5m(spy_bars.tail(140))
        store.upsert_bars_5m(qqq_bars.tail(140))

        predictor = FiveMinutePredictor(
            storage=store,
            target_symbols=["NVDA"],
            config=PredictorConfig(
                model_dir=t_cfg.model_dir,
                model_backend="ssm",
                ssm_seq_len=t_cfg.seq_len,
            ),
            feature_config=feat_cfg,
        )
        pred = predictor.predict_bar("NVDA", bar_ts=ts_list[-1], persist=True)
        print("\n--- Live SSM Prediction Check ---")
        print(pred)
        assert ckpt_path.is_file() and pred is not None
        print("PASS: HybridSSM checkpoint verified end-to-end with FiveMinutePredictor.")


# ----------------------------------------------------------------------
# 6. CLI Entry Point
# ----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill Alpaca + Finnhub history and train System 1 HybridSSMClassifier."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Tickers to include (omit to use --use-default-pool or DEFAULT_LIQUID_POOL).",
    )
    parser.add_argument(
        "--use-default-pool",
        action="store_true",
        help="Train across the built-in 20-stock liquid US equity pool.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["SPY", "QQQ"],
        help="Benchmark index ETFs aligned into features.",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help="Pull N days of historical 5m Alpaca bars (and Finnhub news) before training.",
    )
    parser.add_argument(
        "--skip-news-backfill",
        action="store_true",
        help="During --backfill-days, pull Alpaca bars only (skip Finnhub news scoring).",
    )
    parser.add_argument(
        "--artifact-name",
        default="global_ssm_5m",
        help="Output filename stem in models/ (default: global_ssm_5m -> models/global_ssm_5m.pt).",
    )
    parser.add_argument("--seq-len", type=int, default=64, help="Input 5m bar sequence length.")
    parser.add_argument("--d-model", type=int, default=128, help="Model hidden width.")
    parser.add_argument("--epochs", type=int, default=16, help="Max epochs per fold / final fit.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--n-splits", type=int, default=4, help="Purged walk-forward folds.")
    parser.add_argument("--duckdb-path", default="data/store/market_state.duckdb")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast offline synthetic multi-ticker training + reload verification.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    load_dotenv()
    args = parse_args()

    if args.smoke_test:
        _run_synthetic_smoke_test()
        return

    if args.symbols:
        symbols = sorted({s.upper() for s in args.symbols})
    else:
        symbols = list(DEFAULT_LIQUID_POOL)

    benchmarks = tuple(b.upper() for b in args.benchmarks)
    feat_cfg = FeatureConfig(benchmark_symbols=benchmarks)
    train_cfg = SSMTrainConfig(
        duckdb_path=Path(args.duckdb_path),
        model_dir=Path(args.model_dir),
        benchmark_symbols=benchmarks,
        seq_len=args.seq_len,
        d_model=args.d_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        n_splits=args.n_splits,
    )

    with StorageManager(
        duckdb_path=train_cfg.duckdb_path,
        lancedb_dir=train_cfg.lancedb_dir,
    ) as store:
        if args.backfill_days > 0:
            alpaca_key = os.getenv("ALPACA_API_KEY", "").strip()
            alpaca_secret = os.getenv("ALPACA_SECRET_KEY", "").strip()
            alpaca_feed = _parse_alpaca_feed(os.getenv("ALPACA_FEED", "IEX"))

            all_market_syms = sorted(set(symbols) | set(benchmarks))
            backfill_alpaca_history(
                storage=store,
                symbols=all_market_syms,
                alpaca_api_key=alpaca_key,
                alpaca_secret_key=alpaca_secret,
                days=args.backfill_days,
                feed=alpaca_feed,
            )

            if not args.skip_news_backfill:
                finnhub_key = os.getenv("FINNHUB_API_KEY", "").strip()
                backfill_finnhub_news_and_score(
                    storage=store,
                    symbols=symbols,
                    finnhub_api_key=finnhub_key,
                    days=args.backfill_days,
                )

        blocks = load_multi_ticker_blocks(
            storage=store,
            symbols=symbols,
            feature_config=feat_cfg,
            seq_len=train_cfg.seq_len,
        )
        train_and_save_ssm(
            blocks=blocks,
            artifact_name=args.artifact_name,
            feature_config=feat_cfg,
            train_cfg=train_cfg,
        )


if __name__ == "__main__":
    main()