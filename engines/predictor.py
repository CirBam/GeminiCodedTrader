"""Fast 5-minute calibrated LightGBM predictor with TreeSHAP attribution."""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from data.storage import StorageManager
from engines.sentiment_scorer import SentimentScorer, compute_decayed_sentiment_features

logger = logging.getLogger(__name__)

PredictionCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]
FeatureBuilderFn = Callable[
    [
        pd.DataFrame,                  # target 5m bars (chronological)
        dict[str, pd.DataFrame],       # benchmark 5m bars keyed by symbol (e.g. SPY, QQQ)
        dict[str, float],              # decayed sentiment velocity features
        pd.DataFrame,                  # recent social metrics
        Optional[dict[str, Any]],      # latest Loop 1 dossier snapshot
        datetime,                      # as_of cutoff (bar close timestamp)
    ],
    dict[str, float],
]

CANONICAL_CLASSES = ("DOWN", "FLAT", "UP")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(ts: datetime | pd.Timestamp) -> datetime:
    dt = ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(slots=True)
class PredictorConfig:
    """Artifact paths, lookback sizes, and calibrated confidence thresholds."""

    model_dir: Path = Path("models")
    default_model_filename: str = "global_lgbm_5m.joblib"
    benchmark_symbols: tuple[str, ...] = ("SPY", "QQQ")
    bars_lookback: int = 160              # Enough 5m bars for ATR, RSI, rolling z-scores
    social_lookback_hours: int = 24
    bar_duration_minutes: int = 5

    # Calibrated probability gating thresholds
    moderate_confidence_threshold: float = 0.52
    high_confidence_threshold: float = 0.60
    min_directional_margin: float = 0.04  # Min |P_up - P_down| to emit directional call

    auto_reload_models: bool = True
    top_drivers_count: int = 2


@dataclass(slots=True)
class _LoadedBundle:
    path: Path
    mtime: float
    model: Any
    feature_columns: list[str]
    class_index_map: dict[str, int]       # {"DOWN": idx, "FLAT": idx, "UP": idx}
    model_version: str
    trained_at: str
    feature_medians: dict[str, float] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)


class FiveMinutePredictor:
    """Runs sub-250ms calibrated 5m predictions on every closed target bar."""

    def __init__(
        self,
        storage: StorageManager,
        target_symbols: Sequence[str],
        config: Optional[PredictorConfig] = None,
        sentiment_scorer: Optional[SentimentScorer] = None,
        feature_builder_fn: Optional[FeatureBuilderFn] = None,
        on_prediction: Optional[PredictionCallback] = None,
    ) -> None:
        self.storage = storage
        self.target_symbols = sorted({s.upper() for s in target_symbols})
        self.config = config or PredictorConfig()
        self.sentiment_scorer = sentiment_scorer
        self._feature_builder_fn = feature_builder_fn
        self.on_prediction = on_prediction

        self._lock = threading.RLock()
        self._bundles: dict[str, _LoadedBundle] = {}

        self.config.model_dir = Path(self.config.model_dir)
        self.preload_models()

    # ------------------------------------------------------------------
    # 1. Model Artifact Loading & Hot-Reloading
    # ------------------------------------------------------------------

    def _resolve_model_path(self, symbol: str) -> Optional[Path]:
        """Prefer symbol-specific artifact; fall back to global artifact if present."""
        sym = symbol.upper()
        candidates = [
            self.config.model_dir / f"{sym.lower()}_lgbm_5m.joblib",
            self.config.model_dir / f"{sym}_lgbm_5m.joblib",
            self.config.model_dir / self.config.default_model_filename,
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    @staticmethod
    def _build_class_index_map(
        model: Any,
        explicit_mapping: Optional[dict[Any, str]] = None,
    ) -> dict[str, int]:
        """Map classifier `classes_` to canonical DOWN/FLAT/UP probability indices."""
        classes = list(getattr(model, "classes_", []))
        if len(classes) != 3:
            raise ValueError(
                f"Expected a 3-class classifier (DOWN/FLAT/UP), got classes_={classes}"
            )

        resolved: dict[str, int] = {}
        for idx, raw_cls in enumerate(classes):
            label: Optional[str] = None
            if explicit_mapping and raw_cls in explicit_mapping:
                label = str(explicit_mapping[raw_cls]).upper()
            elif isinstance(raw_cls, str):
                upper = raw_cls.strip().upper()
                if upper in CANONICAL_CLASSES:
                    label = upper
            elif isinstance(raw_cls, (int, np.integer)):
                int_val = int(raw_cls)
                # Supports both {-1, 0, 1} and {0, 1, 2} encodings.
                if set(int(c) for c in classes) == {-1, 0, 1}:
                    label = {-1: "DOWN", 0: "FLAT", 1: "UP"}[int_val]
                elif set(int(c) for c in classes) == {0, 1, 2}:
                    label = {0: "DOWN", 1: "FLAT", 2: "UP"}[int_val]

            if label in CANONICAL_CLASSES:
                resolved[label] = idx

        if set(resolved.keys()) != set(CANONICAL_CLASSES):
            raise ValueError(
                f"Could not map classes_={classes} (mapping={explicit_mapping}) to DOWN/FLAT/UP"
            )
        return resolved

    def load_model(self, symbol: str, force: bool = False) -> Optional[_LoadedBundle]:
        """Load or hot-reload the serialized calibrated LightGBM bundle for `symbol`."""
        sym = symbol.upper()
        path = self._resolve_model_path(sym)
        if path is None:
            return None

        mtime = path.stat().st_mtime
        with self._lock:
            existing = self._bundles.get(sym)
            if (
                not force
                and existing is not None
                and existing.path == path
                and existing.mtime == mtime
            ):
                return existing

            raw = joblib.load(path)
            if not isinstance(raw, dict) or "model" not in raw or "feature_columns" not in raw:
                raise ValueError(
                    f"Invalid model artifact at {path}. Expected dict with 'model' and 'feature_columns'."
                )

            model = raw["model"]
            feature_cols = [str(c) for c in raw["feature_columns"]]
            class_map = self._build_class_index_map(model, raw.get("class_mapping"))

            bundle = _LoadedBundle(
                path=path,
                mtime=mtime,
                model=model,
                feature_columns=feature_cols,
                class_index_map=class_map,
                model_version=str(raw.get("model_version", path.stem)),
                trained_at=str(raw.get("trained_at", "unknown")),
                feature_medians={
                    str(k): float(v) for k, v in (raw.get("feature_medians") or {}).items()
                },
                feature_importances={
                    str(k): float(v)
                    for k, v in (raw.get("feature_importances") or {}).items()
                },
            )
            self._bundles[sym] = bundle
            logger.info(
                "Loaded predictor artifact for %s from %s (version=%s, features=%d)",
                sym,
                path.name,
                bundle.model_version,
                len(bundle.feature_columns),
            )
            return bundle

    def preload_models(self) -> None:
        """Warm-load all available symbol artifacts into RAM on startup."""
        for sym in self.target_symbols:
            try:
                bundle = self.load_model(sym, force=True)
                if bundle is None:
                    logger.warning(
                        "No trained model found for %s in %s. Run pipeline/train_model.py first.",
                        sym,
                        self.config.model_dir,
                    )
            except Exception as exc:
                logger.error("Failed loading model artifact for %s: %s", sym, exc)

    # ------------------------------------------------------------------
    # 2. Feature Assembly & Vector Alignment
    # ------------------------------------------------------------------

    def _get_feature_builder(self) -> FeatureBuilderFn:
        if self._feature_builder_fn is not None:
            return self._feature_builder_fn
        try:
            from pipeline.feature_builder import build_live_feature_row
        except ImportError as exc:
            raise ImportError(
                "No `feature_builder_fn` provided and `pipeline.feature_builder.build_live_feature_row` "
                "could not be imported."
            ) from exc
        self._feature_builder_fn = build_live_feature_row
        return self._feature_builder_fn

    def _fetch_sentiment_features(self, symbol: str, as_of: datetime) -> dict[str, float]:
        if self.sentiment_scorer is not None:
            return self.sentiment_scorer.get_live_sentiment_features(symbol, as_of=as_of)

        events_df = self.storage.get_sentiment_window(
            symbol=symbol,
            as_of=as_of,
            lookback_minutes=960,
        )
        return compute_decayed_sentiment_features(events_df=events_df, as_of=as_of)

    @staticmethod
    def _align_feature_frame(
        feature_dict: dict[str, float],
        bundle: _LoadedBundle,
    ) -> pd.DataFrame:
        """Construct a 1-row DataFrame matching exact training column order."""
        row: dict[str, float] = {}
        missing_cols: list[str] = []

        for col in bundle.feature_columns:
            val = feature_dict.get(col, np.nan)
            if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                missing_cols.append(col)
                row[col] = bundle.feature_medians.get(col, np.nan)
            else:
                row[col] = float(val)

        if missing_cols:
            logger.debug(
                "Aligned feature vector had %d missing/NaN entries (first 5: %s)",
                len(missing_cols),
                missing_cols[:5],
            )

        return pd.DataFrame([row], columns=bundle.feature_columns, dtype=np.float64)

    # ------------------------------------------------------------------
    # 3. Confidence Gating & Fast TreeSHAP Attribution
    # ------------------------------------------------------------------

    def _classify_confidence(
        self,
        p_up: float,
        p_flat: float,
        p_down: float,
    ) -> tuple[str, str]:
        """Map calibrated probabilities to `(predicted_class, confidence_tier)`."""
        cfg = self.config
        best_dir_prob = max(p_up, p_down)
        best_dir_class = "UP" if p_up >= p_down else "DOWN"
        margin = abs(p_up - p_down)

        # Stay neutral when FLAT leads, confidence is below floor, or UP/DOWN are tied.
        if (
            p_flat >= best_dir_prob
            or best_dir_prob < cfg.moderate_confidence_threshold
            or margin < cfg.min_directional_margin
        ):
            return "FLAT", "LOW"

        if best_dir_prob >= cfg.high_confidence_threshold:
            return best_dir_class, "HIGH"

        return best_dir_class, "MODERATE"

    @staticmethod
    def _extract_lgbm_boosters(model: Any) -> list[Any]:
        """Unwrap LightGBM Booster(s) from CalibratedClassifierCV or LGBMClassifier."""
        boosters: list[Any] = []

        # CalibratedClassifierCV holds a list of fold `_CalibratedClassifier` wrappers.
        cal_list = getattr(model, "calibrated_classifiers_", None)
        if cal_list:
            for cal in cal_list:
                est = getattr(cal, "estimator", None) or getattr(cal, "base_estimator", None)
                booster = getattr(est, "booster_", None)
                if booster is not None:
                    boosters.append(booster)
            return boosters

        # Direct LGBMClassifier or Pipeline ending in LGBMClassifier.
        direct_booster = getattr(model, "booster_", None)
        if direct_booster is not None:
            boosters.append(direct_booster)
        return boosters

    def _compute_top_driver(
        self,
        bundle: _LoadedBundle,
        x_frame: pd.DataFrame,
        target_class_idx: int,
    ) -> str:
        """Compute top contributing feature(s) in ~1-3ms via LightGBM pred_contrib."""
        n_features = len(bundle.feature_columns)
        n_classes = len(bundle.class_index_map)
        boosters = self._extract_lgbm_boosters(bundle.model)

        if boosters:
            contrib_rows: list[np.ndarray] = []
            for booster in boosters:
                try:
                    raw = booster.predict(x_frame, pred_contrib=True)
                    arr = np.asarray(raw, dtype=np.float64)

                    if arr.ndim == 2 and arr.shape[1] == n_classes * (n_features + 1):
                        arr = arr.reshape(arr.shape[0], n_classes, n_features + 1)
                        contrib_rows.append(arr[0, target_class_idx, :n_features])
                    elif arr.ndim == 3 and arr.shape[1] == n_classes:
                        contrib_rows.append(arr[0, target_class_idx, :n_features])
                    elif arr.ndim == 2 and arr.shape[1] == n_features + 1:
                        contrib_rows.append(arr[0, :n_features])
                except Exception:
                    continue

            if contrib_rows:
                mean_contrib = np.mean(np.vstack(contrib_rows), axis=0)
                top_k = max(1, int(self.config.top_drivers_count))
                ranked_idx = np.argsort(np.abs(mean_contrib))[::-1][:top_k]
                parts = [
                    f"{bundle.feature_columns[i]} ({mean_contrib[i]:+.2f})"
                    for i in ranked_idx
                    if abs(mean_contrib[i]) > 1e-4
                ]
                if parts:
                    return ", ".join(parts)

        # Fallback: highest-importance non-zero feature present in the current row.
        if bundle.feature_importances:
            ranked = sorted(
                bundle.feature_importances.items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
            for name, _ in ranked:
                if name in x_frame.columns and pd.notna(x_frame.at[0, name]):
                    val = float(x_frame.at[0, name])
                    return f"{name}={val:+.3f}"

        return "n/a"

    # ------------------------------------------------------------------
    # 4. Synchronous Inference & Async Bar-Close Entry Point
    # ------------------------------------------------------------------

    def predict_bar(
        self,
        symbol: str,
        bar_ts: datetime,
        persist: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Run one synchronous 5m calibrated prediction for `symbol` at `bar_ts`."""
        sym = symbol.upper()
        started = time.perf_counter()

        bundle = (
            self.load_model(sym, force=False)
            if self.config.auto_reload_models
            else self._bundles.get(sym)
        )
        if bundle is None:
            logger.warning(
                "Skipping prediction for %s @ %s: no trained model artifact available.",
                sym,
                bar_ts,
            )
            return None

        bar_start_utc = _ensure_utc(bar_ts)
        # All inputs observed up to the close of this 5-minute candle are strictly causal.
        as_of = bar_start_utc + timedelta(minutes=self.config.bar_duration_minutes)

        target_bars = self.storage.get_recent_bars(sym, limit=self.config.bars_lookback)
        if target_bars.empty:
            logger.warning("Skipping prediction for %s: no 5m bars stored in DuckDB.", sym)
            return None

        # Ensure we do not include any bar starting after `bar_start_utc`.
        target_bars["ts"] = pd.to_datetime(target_bars["ts"], utc=True)
        target_bars = target_bars.loc[target_bars["ts"] <= pd.Timestamp(bar_start_utc)]
        if target_bars.empty:
            return None

        bench_bars: dict[str, pd.DataFrame] = {}
        for bench in self.config.benchmark_symbols:
            b_sym = bench.upper()
            if b_sym == sym:
                continue
            b_df = self.storage.get_recent_bars(b_sym, limit=self.config.bars_lookback)
            if not b_df.empty:
                b_df["ts"] = pd.to_datetime(b_df["ts"], utc=True)
                b_df = b_df.loc[b_df["ts"] <= pd.Timestamp(bar_start_utc)]
            bench_bars[b_sym] = b_df

        sentiment_feats = self._fetch_sentiment_features(sym, as_of=as_of)
        social_df = self.storage.get_latest_social_metrics(
            sym,
            as_of=as_of,
            lookback_hours=self.config.social_lookback_hours,
        )
        dossier = self.storage.get_latest_dossier(sym, as_of=as_of)

        builder = self._get_feature_builder()
        raw_features = builder(
            target_bars,
            bench_bars,
            sentiment_feats,
            social_df,
            dossier,
            as_of,
        )
        x_frame = self._align_feature_frame(raw_features, bundle)

        with self._lock:
            probs = bundle.model.predict_proba(x_frame)[0]

        p_down = float(probs[bundle.class_index_map["DOWN"]])
        p_flat = float(probs[bundle.class_index_map["FLAT"]])
        p_up = float(probs[bundle.class_index_map["UP"]])

        # Normalize minor floating-point drift so displayed probabilities sum to 1.0.
        total_p = p_down + p_flat + p_up
        if total_p > 0:
            p_down, p_flat, p_up = p_down / total_p, p_flat / total_p, p_up / total_p

        predicted_class, confidence_tier = self._classify_confidence(p_up, p_flat, p_down)
        driver_class = predicted_class if predicted_class != "FLAT" else (
            "UP" if p_up >= p_down else "DOWN"
        )
        top_driver = self._compute_top_driver(
            bundle=bundle,
            x_frame=x_frame,
            target_class_idx=bundle.class_index_map[driver_class],
        )

        predicted_at = _utc_now()
        latency_ms = (time.perf_counter() - started) * 1000.0

        if persist:
            self.storage.save_prediction_5m(
                symbol=sym,
                bar_ts=bar_start_utc,
                p_up=p_up,
                p_flat=p_flat,
                p_down=p_down,
                predicted_class=predicted_class,
                confidence_tier=confidence_tier,
                model_version=bundle.model_version,
                top_driver=top_driver,
                predicted_at=predicted_at,
            )

        result = {
            "symbol": sym,
            "bar_ts": bar_start_utc,
            "predicted_at": predicted_at,
            "p_up": p_up,
            "p_flat": p_flat,
            "p_down": p_down,
            "predicted_class": predicted_class,
            "confidence_tier": confidence_tier,
            "top_driver": top_driver,
            "model_version": bundle.model_version,
            "latency_ms": round(latency_ms, 2),
            "macro_bias": float(dossier["macro_bias"]) if dossier else 0.0,
        }

        logger.info(
            "5m Prediction | %s @ %s | %s [%s] | Up=%.1f%% Flat=%.1f%% Down=%.1f%% | "
            "Driver: %s | %.1fms",
            sym,
            bar_start_utc.strftime("%H:%M UTC"),
            predicted_class,
            confidence_tier,
            p_up * 100.0,
            p_flat * 100.0,
            p_down * 100.0,
            top_driver,
            latency_ms,
        )
        return result

    async def handle_bar_close(
        self,
        symbol: str,
        bar_dict: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Async callback wired directly into `MarketFeedManager(on_bar_close=...)`."""
        sym = symbol.upper()
        # Only score target stocks; benchmark closes (SPY/QQQ) only update DuckDB.
        if sym not in self.target_symbols:
            return None

        bar_ts = bar_dict["ts"]
        result = await asyncio.to_thread(self.predict_bar, sym, bar_ts, True)
        if result is None:
            return None

        if self.on_prediction is not None:
            try:
                res = self.on_prediction(sym, result)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.exception("on_prediction callback failed for %s: %s", sym, exc)

        return result


# ----------------------------------------------------------------------
# Quick Local Smoke Test (Run directly inside PyCharm)
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from lightgbm import LGBMClassifier
    from sklearn.calibration import CalibratedClassifierCV

    logging.basicConfig(level=logging.INFO)

    test_dir = Path("data/store_smoke_test")
    models_dir = test_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build a tiny synthetic calibrated LightGBM artifact to verify inference + TreeSHAP.
    rng = np.random.default_rng(42)
    feat_cols = ["ret_5m", "vwap_dist_pct", "sent_decay_15m", "macro_bias"]
    X_syn = pd.DataFrame(rng.normal(0.0, 1.0, size=(240, len(feat_cols))), columns=feat_cols)
    score = 0.9 * X_syn["sent_decay_15m"] + 0.6 * X_syn["vwap_dist_pct"] + rng.normal(0, 0.5, 240)
    y_syn = np.where(score > 0.5, 1, np.where(score < -0.5, -1, 0))

    base = LGBMClassifier(
        n_estimators=30,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    cal.fit(X_syn, y_syn)

    artifact_path = models_dir / "nvda_lgbm_5m.joblib"
    joblib.dump(
        {
            "model": cal,
            "feature_columns": feat_cols,
            "class_mapping": {-1: "DOWN", 0: "FLAT", 1: "UP"},
            "model_version": "smoke_v1",
            "trained_at": _utc_now().isoformat(),
        },
        artifact_path,
    )

    # 2. Run timed end-to-end prediction against StorageManager.
    def _dummy_builder(bars, bench, sent, social, dossier, as_of):
        last = bars.iloc[-1]
        vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else float(last["close"])
        return {
            "ret_5m": (float(last["close"]) - float(last["open"])) / float(last["open"]),
            "vwap_dist_pct": (float(last["close"]) - vwap) / vwap,
            "sent_decay_15m": float(sent.get("sent_decay_15m", 0.65)),
            "macro_bias": float(dossier["macro_bias"]) if dossier else 0.35,
        }

    with StorageManager(
        duckdb_path=test_dir / "predictor_test.duckdb",
        lancedb_dir=test_dir / "predictor_lancedb",
        embedding_dim=4,
    ) as store:
        now = _utc_now().replace(second=0, microsecond=0)
        bar_ts = now - timedelta(minutes=5)
        store.upsert_bars_5m(
            pd.DataFrame(
                [
                    {
                        "symbol": "NVDA",
                        "ts": bar_ts,
                        "open": 141.00,
                        "high": 142.10,
                        "low": 140.90,
                        "close": 141.95,
                        "volume": 380_000,
                        "vwap": 141.40,
                        "trade_count": 2900,
                    }
                ]
            )
        )
        store.save_dossier_snapshot(
            symbol="NVDA",
            macro_bias=0.45,
            summary_md="Strong guidance momentum.",
            catalysts=["Data center demand"],
            risks=["Export controls"],
            model_name="qwen3:14b",
            generated_at=bar_ts,
        )

        predictor = FiveMinutePredictor(
            storage=store,
            target_symbols=["NVDA"],
            config=PredictorConfig(model_dir=models_dir),
            feature_builder_fn=_dummy_builder,
        )
        pred = predictor.predict_bar("NVDA", bar_ts=bar_ts, persist=True)
        print("Prediction output:", pred)
        print("Stored in DuckDB:\n", store.get_recent_predictions("NVDA", limit=5))