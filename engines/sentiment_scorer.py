"""GPU-resident FinSense-ModernBERT scorer and time-decayed sentiment velocity engine."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data.storage import StorageManager

logger = logging.getLogger(__name__)

ShockCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(ts: datetime | pd.Timestamp) -> datetime:
    if isinstance(ts, pd.Timestamp):
        dt = ts.to_pydatetime()
    else:
        dt = ts
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(slots=True)
class SentimentScorerConfig:
    """Model, hardware, decay half-life, and shock-alert settings."""

    model_name: str = "AnkitAI/FinSense-ModernBERT-Financial-News-Sentiment-Analysis"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    batch_size: int = 32
    max_length: int = 192
    half_lives_minutes: tuple[int, ...] = (15, 60, 240)
    volume_window_minutes: int = 60
    volume_baseline_days: int = 30
    shock_polarity_threshold: float = 0.72
    shock_volume_z_threshold: float = 2.5


def compute_decayed_sentiment_features(
    events_df: pd.DataFrame,
    as_of: datetime,
    half_lives_minutes: Sequence[int] = (15, 60, 240),
    volume_window_minutes: int = 60,
    baseline_hourly_mean: Optional[float] = None,
    baseline_hourly_std: Optional[float] = None,
) -> dict[str, float]:
    """Compute leak-free exponential-decay sentiment and velocity features at `as_of`.

    Designed to be called identically by live 5m inference and offline walk-forward
    training so there is zero training-serving skew.
    """
    cutoff = _ensure_utc(as_of)
    sorted_hl = tuple(sorted(int(h) for h in half_lives_minutes))
    features: dict[str, float] = {}

    if events_df is None or events_df.empty:
        for hl in sorted_hl:
            features[f"sent_decay_{hl}m"] = 0.0
            features[f"sent_mass_{hl}m"] = 0.0
        features["sent_velocity_short_mid"] = 0.0
        features["sent_velocity_short_long"] = 0.0
        features["sent_latest_polarity"] = 0.0
        features["sent_minutes_since_last"] = float(max(sorted_hl, default=240))
        features["news_count_window"] = 0.0
        features["news_volume_zscore"] = 0.0
        return features

    pub_series = pd.to_datetime(events_df["published_at"], utc=True)
    # Strict causal filter: ignore any event timestamped after `as_of`.
    mask = pub_series <= pd.Timestamp(cutoff)
    if not mask.any():
        return compute_decayed_sentiment_features(
            events_df=events_df.iloc[0:0],
            as_of=cutoff,
            half_lives_minutes=sorted_hl,
            volume_window_minutes=volume_window_minutes,
            baseline_hourly_mean=baseline_hourly_mean,
            baseline_hourly_std=baseline_hourly_std,
        )

    valid = events_df.loc[mask]
    pub_valid = pub_series.loc[mask]
    ages_min = (pd.Timestamp(cutoff) - pub_valid).dt.total_seconds().to_numpy(dtype=np.float64) / 60.0
    ages_min = np.maximum(ages_min, 0.0)
    polarities = valid["polarity"].to_numpy(dtype=np.float64)

    ln2 = math.log(2.0)
    decay_means: list[float] = []
    for hl in sorted_hl:
        weights = np.exp(-ln2 * ages_min / float(hl))
        w_sum = float(weights.sum())
        weighted_mean = float(np.dot(weights, polarities) / w_sum) if w_sum > 1e-9 else 0.0
        features[f"sent_decay_{hl}m"] = weighted_mean
        # Effective decayed headline mass captures both recency and volume intensity.
        features[f"sent_mass_{hl}m"] = w_sum
        decay_means.append(weighted_mean)

    # Sentiment velocity = faster half-life minus slower half-life (breaking shift).
    short_val = decay_means[0]
    mid_val = decay_means[1] if len(decay_means) > 1 else decay_means[0]
    long_val = decay_means[-1]
    features["sent_velocity_short_mid"] = short_val - mid_val
    features["sent_velocity_short_long"] = short_val - long_val

    latest_idx = int(np.argmin(ages_min))
    features["sent_latest_polarity"] = float(polarities[latest_idx])
    features["sent_minutes_since_last"] = float(ages_min[latest_idx])

    recent_count = float(np.sum(ages_min <= float(volume_window_minutes)))
    features["news_count_window"] = recent_count

    if baseline_hourly_mean is not None and baseline_hourly_std is not None:
        scale = float(volume_window_minutes) / 60.0
        exp_mean = baseline_hourly_mean * scale
        exp_std = max(baseline_hourly_std * math.sqrt(scale), 0.5)
        features["news_volume_zscore"] = float((recent_count - exp_mean) / exp_std)
    else:
        # Conservative fallback when < 2 days of local news history exist.
        features["news_volume_zscore"] = float(max(0.0, recent_count - 1.0) / 1.5)

    return features


class SentimentScorer:
    """Loads FinSense-ModernBERT once into VRAM and scores financial news streams."""

    def __init__(
        self,
        storage: StorageManager,
        config: Optional[SentimentScorerConfig] = None,
        on_sentiment_shock: Optional[ShockCallback] = None,
    ) -> None:
        self.storage = storage
        self.config = config or SentimentScorerConfig()
        self.on_sentiment_shock = on_sentiment_shock
        self._infer_lock = threading.Lock()

        self.device = self._resolve_device(self.config.device)
        self.dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )

        logger.info(
            "Loading sentiment model '%s' on %s (%s)...",
            self.config.model_name,
            self.device,
            self.dtype,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config.model_name,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()

        self._pos_idx, self._neg_idx, self._neu_idx = self._resolve_label_indices()
        logger.info(
            "SentimentScorer ready | label map: pos=%d, neg=%d, neu=%d",
            self._pos_idx,
            self._neg_idx,
            self._neu_idx,
        )

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        req = requested.lower()
        if req == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if req == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested for SentimentScorer but unavailable; falling back to CPU.")
            return torch.device("cpu")
        return torch.device(req)

    def _resolve_label_indices(self) -> tuple[int, int, int]:
        """Map positive/negative/neutral IDs dynamically from checkpoint config."""
        id2label = getattr(self.model.config, "id2label", None) or {}
        pos_idx = neg_idx = neu_idx = None

        for idx_raw, label_raw in id2label.items():
            idx = int(idx_raw)
            lbl = str(label_raw).strip().lower()
            if "pos" in lbl:
                pos_idx = idx
            elif "neg" in lbl:
                neg_idx = idx
            elif "neu" in lbl:
                neu_idx = idx

        if pos_idx is None or neg_idx is None or neu_idx is None:
            raise ValueError(
                f"Could not resolve positive/negative/neutral labels from id2label={id2label}"
            )
        return pos_idx, neg_idx, neu_idx

    # ------------------------------------------------------------------
    # 1. Core Micro-Batch Inference
    # ------------------------------------------------------------------

    def score_texts(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """Score a batch of financial headlines/sentences in VRAM.

        Returns dicts with `p_pos`, `p_neg`, `p_neu`, and `polarity = p_pos - p_neg`.
        """
        if not texts:
            return []

        results: list[dict[str, float]] = []
        bs = max(1, int(self.config.batch_size))

        with self._infer_lock, torch.inference_mode():
            for start in range(0, len(texts), bs):
                batch = [str(t or "").strip() for t in texts[start : start + bs]]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.config.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device, non_blocking=True) for k, v in encoded.items()}

                logits = self.model(**encoded).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

                for row in probs:
                    p_pos = float(row[self._pos_idx])
                    p_neg = float(row[self._neg_idx])
                    p_neu = float(row[self._neu_idx])
                    results.append(
                        {
                            "p_pos": p_pos,
                            "p_neg": p_neg,
                            "p_neu": p_neu,
                            "polarity": p_pos - p_neg,
                        }
                    )

        return results

    # ------------------------------------------------------------------
    # 2. TextFeedManager Integration (Score -> DuckDB -> Shock Alert)
    # ------------------------------------------------------------------

    def score_and_store_batch(
        self,
        items: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        """Score incoming TextFeedManager items and persist them to DuckDB.

        Returns `(scored_events, shock_alerts_by_symbol)`.
        """
        if not items:
            return [], {}

        # Combine headline + concise summary prefix when available, keeping financial news register.
        texts: list[str] = []
        for item in items:
            headline = str(item.get("headline", "")).strip()
            summary = str(item.get("summary", "")).strip()
            if summary and summary.lower() != headline.lower():
                texts.append(f"{headline}. {summary[:240]}")
            else:
                texts.append(headline)

        scores = self.score_texts(texts)
        ingested_at = _utc_now()
        scored_events: list[dict[str, Any]] = []
        touched_symbols: set[str] = set()

        for item, sc in zip(items, scores):
            sym = str(item["symbol"]).upper()
            touched_symbols.add(sym)
            scored_events.append(
                {
                    "event_id": item["event_id"],
                    "symbol": sym,
                    "source": item["source"],
                    "published_at": _ensure_utc(item["published_at"]),
                    "ingested_at": ingested_at,
                    "headline": item["headline"],
                    "url": item.get("url"),
                    "p_pos": sc["p_pos"],
                    "p_neg": sc["p_neg"],
                    "p_neu": sc["p_neu"],
                    "polarity": sc["polarity"],
                }
            )

        self.storage.upsert_sentiment_events(scored_events)

        # Evaluate whether any symbol experienced a fresh breaking-news shock.
        shock_alerts: dict[str, dict[str, Any]] = {}
        recent_cutoff = ingested_at - timedelta(minutes=20)
        for sym in touched_symbols:
            sym_recent = [
                ev
                for ev in scored_events
                if ev["symbol"] == sym and ev["published_at"] >= recent_cutoff
            ]
            if not sym_recent:
                continue

            peak_event = max(sym_recent, key=lambda e: abs(e["polarity"]))
            live_feats = self.get_live_sentiment_features(sym, as_of=ingested_at)

            if (
                abs(peak_event["polarity"]) >= self.config.shock_polarity_threshold
                or live_feats["news_volume_zscore"] >= self.config.shock_volume_z_threshold
            ):
                shock_alerts[sym] = {
                    "symbol": sym,
                    "triggered_at": ingested_at,
                    "headline": peak_event["headline"],
                    "polarity": peak_event["polarity"],
                    "news_volume_zscore": live_feats["news_volume_zscore"],
                    "sent_decay_15m": live_feats.get("sent_decay_15m", 0.0),
                }

        return scored_events, shock_alerts

    async def handle_news_batch(self, items: list[dict[str, Any]]) -> None:
        """Async callback wired directly into `TextFeedManager(on_news_batch=...)`."""
        if not items:
            return

        scored_events, shock_alerts = await asyncio.to_thread(
            self.score_and_store_batch, items
        )
        logger.info("Scored and persisted %d sentiment events.", len(scored_events))

        if shock_alerts and self.on_sentiment_shock is not None:
            for sym, payload in shock_alerts.items():
                logger.info(
                    "Sentiment shock detected for %s (polarity=%.2f, vol_z=%.2f): %s",
                    sym,
                    payload["polarity"],
                    payload["news_volume_zscore"],
                    payload["headline"][:90],
                )
                try:
                    res = self.on_sentiment_shock(sym, payload)
                    if inspect.isawaitable(res):
                        await res
                except Exception as exc:
                    logger.exception("on_sentiment_shock callback failed for %s: %s", sym, exc)

    # ------------------------------------------------------------------
    # 3. Live Time-Decayed Feature Extraction (DuckDB -> Feature Dict)
    # ------------------------------------------------------------------

    def _estimate_hourly_news_baseline(
        self,
        symbol: str,
        as_of: datetime,
    ) -> tuple[Optional[float], Optional[float]]:
        """Compute rolling hourly headline mean/std over past N days up to `as_of`."""
        lookback_minutes = self.config.volume_baseline_days * 24 * 60
        hist = self.storage.get_sentiment_window(
            symbol=symbol,
            as_of=as_of,
            lookback_minutes=lookback_minutes,
        )
        if hist.empty:
            return None, None

        pub = pd.to_datetime(hist["published_at"], utc=True)
        span_hours = (pub.max() - pub.min()).total_seconds() / 3600.0
        if span_hours < 24.0:
            return None, None

        # Count headlines per active hour bucket across the observed baseline span.
        hourly_counts = pub.dt.floor("h").value_counts()
        total_hours = max(int(math.ceil(span_hours)), len(hourly_counts))
        zeros = max(0, total_hours - len(hourly_counts))
        counts = np.concatenate([hourly_counts.to_numpy(dtype=np.float64), np.zeros(zeros)])
        return float(counts.mean()), float(counts.std(ddof=0))

    def get_live_sentiment_features(
        self,
        symbol: str,
        as_of: Optional[datetime] = None,
    ) -> dict[str, float]:
        """Pull recent scored events from DuckDB and return decayed velocity features."""
        cutoff = _ensure_utc(as_of or _utc_now())
        # Fetch 4x the longest half-life (~960 min for 240m HL) so tail weights are < 6%.
        max_hl = max(self.config.half_lives_minutes)
        lookback_min = max(max_hl * 4, self.config.volume_window_minutes)

        events_df = self.storage.get_sentiment_window(
            symbol=symbol,
            as_of=cutoff,
            lookback_minutes=lookback_min,
        )
        mean_h, std_h = self._estimate_hourly_news_baseline(symbol, cutoff)

        return compute_decayed_sentiment_features(
            events_df=events_df,
            as_of=cutoff,
            half_lives_minutes=self.config.half_lives_minutes,
            volume_window_minutes=self.config.volume_window_minutes,
            baseline_hourly_mean=mean_h,
            baseline_hourly_std=std_h,
        )

    def unload(self) -> None:
        """Release model weights from VRAM cleanly on shutdown."""
        with self._infer_lock:
            self.model.to("cpu")
            if self.device.type == "cuda":
                torch.cuda.empty_cache()


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    with StorageManager(
        duckdb_path="data/store_smoke_test/test.duckdb",
        lancedb_dir="data/store_smoke_test/test_lancedb",
        embedding_dim=4,
    ) as store:
        scorer = SentimentScorer(storage=store)
        now = _utc_now()
        sample_news = [
            {
                "event_id": "smoke_001",
                "symbol": "NVDA",
                "source": "finnhub:reuters",
                "published_at": now - timedelta(minutes=4),
                "headline": "NVIDIA raises quarterly revenue guidance well above consensus on surging AI server orders",
                "summary": "Data center demand exceeded supply across major hyperscalers.",
                "url": "https://example.com/1",
            },
            {
                "event_id": "smoke_002",
                "symbol": "NVDA",
                "source": "finnhub:bloomberg",
                "published_at": now - timedelta(minutes=50),
                "headline": "Company files routine Form 8-K announcing annual shareholder meeting date",
                "summary": "",
                "url": "https://example.com/2",
            },
            {
                "event_id": "smoke_003",
                "symbol": "NVDA",
                "source": "marketaux:cnbc",
                "published_at": now - timedelta(minutes=180),
                "headline": "Regulators weigh additional export restrictions on high-end accelerator shipments",
                "summary": "Analysts warn of potential near-term margin headwinds.",
                "url": "https://example.com/3",
            },
        ]

        scored, alerts = scorer.score_and_store_batch(sample_news)
        for ev in scored:
            print(
                f"{ev['polarity']:+.3f} (pos={ev['p_pos']:.2f}, neg={ev['p_neg']:.2f}) | {ev['headline']}"
            )

        print("Shock alerts:", alerts)
        print("Decayed sentiment features:", scorer.get_live_sentiment_features("NVDA", as_of=now))
        scorer.unload()