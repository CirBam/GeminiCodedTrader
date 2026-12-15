"""Fast 5-minute predictor supporting LightGBM, PyTorch Transformer-SSM, or Ensemble."""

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
import torch

from data.storage import StorageManager
from engines.sentiment_scorer import SentimentScorer, compute_decayed_sentiment_features
from pipeline.feature_builder import FeatureConfig, build_live_feature_window

logger = logging.getLogger(__name__)

PredictionCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]
FeatureBuilderFn = Callable[
    [
        pd.DataFrame,
        dict[str, pd.DataFrame],
        dict[str, float],
        pd.DataFrame,
        Optional[dict[str, Any]],
        datetime,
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
    """Artifact paths, backend routing, lookbacks, and calibrated confidence gates."""

    model_dir: Path = Path("models")
    model_backend: str = "auto"                # "auto" | "lgbm" | "ssm" | "ensemble"
    default_model_filename: str = "global_lgbm_5m.joblib"
    default_ssm_filename: str = "global_ssm_5m.pt"
    ssm_device: str = "auto"                   # "auto" | "cuda" | "cpu"
    ssm_seq_len: int = 64
    ensemble_ssm_weight: float = 0.50          # Weight on SSM when ensembling with LGBM

    benchmark_symbols: tuple[str, ...] = ("SPY", "QQQ")
    bars_lookback: int = 160
    social_lookback_hours: int = 24
    bar_duration_minutes: int = 5

    moderate_confidence_threshold: float = 0.52
    high_confidence_threshold: float = 0.60
    min_directional_margin: float = 0.04

    auto_reload_models: bool = True
    top_drivers_count: int = 2


@dataclass(slots=True)
class _LoadedLGBMBundle:
    path: Path
    mtime: float
    model: Any
    feature_columns: list[str]
    class_index_map: dict[str, int]
    model_version: str
    trained_at: str
    feature_medians: dict[str, float] = field(default_factory=dict)
    feature_importances: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class _LoadedSSMBundle:
    path: Path
    mtime: float
    model: torch.nn.Module
    device: torch.device
    feature_columns: list[str]
    feature_means: np.ndarray
    feature_stds: np.ndarray
    seq_len: int
    temperature: float
    class_index_map: dict[str, int]
    model_version: str
    trained_at: str


class FiveMinutePredictor:
    """Runs sub-250ms calibrated 5m predictions via LightGBM, Transformer-SSM, or Ensemble."""

    def __init__(
        self,
        storage: StorageManager,
        target_symbols: Sequence[str],
        config: Optional[PredictorConfig] = None,
        sentiment_scorer: Optional[SentimentScorer] = None,
        feature_builder_fn: Optional[FeatureBuilderFn] = None,
        feature_config: Optional[FeatureConfig] = None,
        on_prediction: Optional[PredictionCallback] = None,
    ) -> None:
        self.storage = storage
        self.target_symbols = sorted({s.upper() for s in target_symbols})
        self.config = config or PredictorConfig()
        self.sentiment_scorer = sentiment_scorer
        self._feature_builder_fn = feature_builder_fn
        self.feature_config = feature_config or FeatureConfig(
            benchmark_symbols=self.config.benchmark_symbols
        )
        self.on_prediction = on_prediction

        self._lock = threading.RLock()
        self._lgbm_bundles: dict[str, _LoadedLGBMBundle] = {}
        self._ssm_bundles: dict[str, _LoadedSSMBundle] = {}
        self._ssm_device = self._resolve_torch_device(self.config.ssm_device)

        self.config.model_dir = Path(self.config.model_dir)
        self.preload_models()

    @staticmethod
    def _resolve_torch_device(requested: str) -> torch.device:
        req = requested.lower()
        if req == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if req == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested for SSM predictor but unavailable; using CPU.")
            return torch.device("cpu")
        return torch.device(req)

    # ------------------------------------------------------------------
    # 1. Artifact Discovery & Hot-Reloading (LightGBM + PyTorch SSM)
    # ------------------------------------------------------------------

    def _resolve_lgbm_path(self, symbol: str) -> Optional[Path]:
        sym = symbol.upper()
        for path in (
            self.config.model_dir / f"{sym.lower()}_lgbm_5m.joblib",
            self.config.model_dir / f"{sym}_lgbm_5m.joblib",
            self.config.model_dir / self.config.default_model_filename,
        ):
            if path.is_file():
                return path
        return None

    def _resolve_ssm_path(self, symbol: str) -> Optional[Path]:
        sym = symbol.upper()
        for path in (
            self.config.model_dir / f"{sym.lower()}_ssm_5m.pt",
            self.config.model_dir / f"{sym}_ssm_5m.pt",
            self.config.model_dir / self.config.default_ssm_filename,
        ):
            if path.is_file():
                return path
        return None

    @staticmethod
    def _build_class_index_map(
        classes: Sequence[Any],
        explicit_mapping: Optional[dict[Any, str]] = None,
    ) -> dict[str, int]:
        if len(classes) != 3:
            raise ValueError(f"Expected 3-class classifier, got classes={classes}")

        resolved: dict[str, int] = {}
        for idx, raw_cls in enumerate(classes):
            label: Optional[str] = None
            if explicit_mapping and raw_cls in explicit_mapping:
                label = str(explicit_mapping[raw_cls]).upper()
            elif isinstance(raw_cls, str) and raw_cls.strip().upper() in CANONICAL_CLASSES:
                label = raw_cls.strip().upper()
            elif isinstance(raw_cls, (int, np.integer)):
                int_val = int(raw_cls)
                cls_set = {int(c) for c in classes}
                if cls_set == {-1, 0, 1}:
                    label = {-1: "DOWN", 0: "FLAT", 1: "UP"}[int_val]
                elif cls_set == {0, 1, 2}:
                    label = {0: "DOWN", 1: "FLAT", 2: "UP"}[int_val]

            if label in CANONICAL_CLASSES:
                resolved[label] = idx

        if set(resolved.keys()) != set(CANONICAL_CLASSES):
            raise ValueError(f"Could not map classes={classes} to DOWN/FLAT/UP")
        return resolved

    def load_lgbm_model(self, symbol: str, force: bool = False) -> Optional[_LoadedLGBMBundle]:
        sym = symbol.upper()
        path = self._resolve_lgbm_path(sym)
        if path is None:
            return None

        mtime = path.stat().st_mtime
        with self._lock:
            existing = self._lgbm_bundles.get(sym)
            if not force and existing is not None and existing.path == path and existing.mtime == mtime:
                return existing

            raw = joblib.load(path)
            if not isinstance(raw, dict) or "model" not in raw or "feature_columns" not in raw:
                raise ValueError(f"Invalid LightGBM artifact at {path}")

            model = raw["model"]
            class_map = self._build_class_index_map(
                list(getattr(model, "classes_", [])),
                raw.get("class_mapping"),
            )
            bundle = _LoadedLGBMBundle(
                path=path,
                mtime=mtime,
                model=model,
                feature_columns=[str(c) for c in raw["feature_columns"]],
                class_index_map=class_map,
                model_version=str(raw.get("model_version", path.stem)),
                trained_at=str(raw.get("trained_at", "unknown")),
                feature_medians={str(k): float(v) for k, v in (raw.get("feature_medians") or {}).items()},
                feature_importances={str(k): float(v) for k, v in (raw.get("feature_importances") or {}).items()},
            )
            self._lgbm_bundles[sym] = bundle
            logger.info("Loaded LightGBM artifact for %s from %s", sym, path.name)
            return bundle

    def load_ssm_model(self, symbol: str, force: bool = False) -> Optional[_LoadedSSMBundle]:
        sym = symbol.upper()
        path = self._resolve_ssm_path(sym)
        if path is None:
            return None

        mtime = path.stat().st_mtime
        with self._lock:
            existing = self._ssm_bundles.get(sym)
            if not force and existing is not None and existing.path == path and existing.mtime == mtime:
                return existing

            try:
                from models.hybrid_ssm import HybridSSMClassifier, HybridSSMConfig
            except ImportError as exc:
                logger.warning(
                    "Found SSM checkpoint %s but `models/hybrid_ssm.py` is not available: %s",
                    path.name,
                    exc,
                )
                return None

            ckpt = torch.load(path, map_location=self._ssm_device, weights_only=False)
            model_cfg_dict = ckpt["model_config"]
            model = HybridSSMClassifier(HybridSSMConfig(**model_cfg_dict))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self._ssm_device)
            model.eval()

            feat_cols = [str(c) for c in ckpt["feature_columns"]]
            means = np.asarray(ckpt["feature_means"], dtype=np.float64)
            stds = np.maximum(np.asarray(ckpt["feature_stds"], dtype=np.float64), 1e-6)
            class_map = self._build_class_index_map(
                [0, 1, 2],
                ckpt.get("class_mapping", {0: "DOWN", 1: "FLAT", 2: "UP"}),
            )

            bundle = _LoadedSSMBundle(
                path=path,
                mtime=mtime,
                model=model,
                device=self._ssm_device,
                feature_columns=feat_cols,
                feature_means=means,
                feature_stds=stds,
                seq_len=int(ckpt.get("seq_len", self.config.ssm_seq_len)),
                temperature=max(0.05, float(ckpt.get("temperature", 1.0))),
                class_index_map=class_map,
                model_version=str(ckpt.get("model_version", path.stem)),
                trained_at=str(ckpt.get("trained_at", "unknown")),
            )
            self._ssm_bundles[sym] = bundle
            logger.info(
                "Loaded Transformer-SSM artifact for %s from %s on %s (seq_len=%d, T=%.3f)",
                sym,
                path.name,
                self._ssm_device,
                bundle.seq_len,
                bundle.temperature,
            )
            return bundle

    def load_model(self, symbol: str, force: bool = False) -> bool:
        """Load available LGBM and/or SSM artifacts for `symbol`; returns True if any loaded."""
        backend = self.config.model_backend.lower()
        loaded_any = False

        if backend in ("auto", "lgbm", "ensemble"):
            if self.load_lgbm_model(symbol, force=force) is not None:
                loaded_any = True
        if backend in ("auto", "ssm", "ensemble"):
            if self.load_ssm_model(symbol, force=force) is not None:
                loaded_any = True

        return loaded_any

    def preload_models(self) -> None:
        for sym in self.target_symbols:
            try:
                if not self.load_model(sym, force=True):
                    logger.warning(
                        "No trained model found for %s in %s. Run pipeline/train_model.py or pipeline/train_ssm.py.",
                        sym,
                        self.config.model_dir,
                    )
            except Exception as exc:
                logger.error("Failed loading model artifact(s) for %s: %s", sym, exc)

    # ------------------------------------------------------------------
    # 2. Backend Inference Helpers (LightGBM + PyTorch SSM)
    # ------------------------------------------------------------------

    def _get_feature_builder(self) -> FeatureBuilderFn:
        if self._feature_builder_fn is not None:
            return self._feature_builder_fn
        from pipeline.feature_builder import build_live_feature_row

        self._feature_builder_fn = build_live_feature_row
        return self._feature_builder_fn

    def _fetch_sentiment_features(self, symbol: str, as_of: datetime) -> dict[str, float]:
        if self.sentiment_scorer is not None:
            return self.sentiment_scorer.get_live_sentiment_features(symbol, as_of=as_of)
        events_df = self.storage.get_sentiment_window(symbol=symbol, as_of=as_of, lookback_minutes=960)
        return compute_decayed_sentiment_features(events_df=events_df, as_of=as_of)

    @staticmethod
    def _align_lgbm_frame(feature_dict: dict[str, float], bundle: _LoadedLGBMBundle) -> pd.DataFrame:
        row: dict[str, float] = {}
        for col in bundle.feature_columns:
            val = feature_dict.get(col, np.nan)
            if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                row[col] = bundle.feature_medians.get(col, np.nan)
            else:
                row[col] = float(val)
        return pd.DataFrame([row], columns=bundle.feature_columns, dtype=np.float64)

    def _predict_lgbm(
        self,
        bundle: _LoadedLGBMBundle,
        target_bars: pd.DataFrame,
        bench_bars: dict[str, pd.DataFrame],
        sentiment_feats: dict[str, float],
        social_df: pd.DataFrame,
        dossier: Optional[dict[str, Any]],
        as_of: datetime,
    ) -> tuple[tuple[float, float, float], pd.DataFrame]:
        builder = self._get_feature_builder()
        raw_features = builder(target_bars, bench_bars, sentiment_feats, social_df, dossier, as_of)
        x_frame = self._align_lgbm_frame(raw_features, bundle)

        with self._lock:
            probs = bundle.model.predict_proba(x_frame)[0]

        p_down = float(probs[bundle.class_index_map["DOWN"]])
        p_flat = float(probs[bundle.class_index_map["FLAT"]])
        p_up = float(probs[bundle.class_index_map["UP"]])
        return (p_down, p_flat, p_up), x_frame

    def _predict_ssm(
        self,
        bundle: _LoadedSSMBundle,
        symbol: str,
        target_bars: pd.DataFrame,
        bench_bars: dict[str, pd.DataFrame],
        social_df: pd.DataFrame,
        dossier: Optional[dict[str, Any]],
        as_of: datetime,
    ) -> tuple[tuple[float, float, float], str]:
        """Run System 1 Transformer-SSM forward pass + fast last-step saliency driver."""
        window_minutes = bundle.seq_len * self.config.bar_duration_minutes + 960
        sent_events_df = self.storage.get_sentiment_window(
            symbol=symbol,
            as_of=as_of,
            lookback_minutes=window_minutes,
        )
        dossiers_df = (
            pd.DataFrame([{"generated_at": dossier["generated_at"], "macro_bias": dossier["macro_bias"]}])
            if dossier is not None
            else None
        )

        win_df = build_live_feature_window(
            target_bars=target_bars,
            benchmark_bars=bench_bars,
            sentiment_df=sent_events_df,
            social_df=social_df,
            dossiers_df=dossiers_df,
            seq_len=bundle.seq_len,
            config=self.feature_config,
        )

        aligned = np.empty((bundle.seq_len, len(bundle.feature_columns)), dtype=np.float64)
        for idx, col in enumerate(bundle.feature_columns):
            if col in win_df.columns:
                aligned[:, idx] = win_df[col].to_numpy(dtype=np.float64)
            else:
                aligned[:, idx] = bundle.feature_means[idx]

        nan_mask = ~np.isfinite(aligned)
        if nan_mask.any():
            aligned = np.where(nan_mask, bundle.feature_means[None, :], aligned)

        normed = np.clip(
            (aligned - bundle.feature_means[None, :]) / bundle.feature_stds[None, :],
            -8.0,
            8.0,
        ).astype(np.float32)

        x_tensor = torch.from_numpy(normed).unsqueeze(0).to(bundle.device)

        with self._lock, torch.inference_mode():
            logits = bundle.model(x_tensor)
            scaled = logits.float() / bundle.temperature
            probs = torch.softmax(scaled, dim=-1)[0].cpu().numpy()

        p_down = float(probs[bundle.class_index_map["DOWN"]])
        p_flat = float(probs[bundle.class_index_map["FLAT"]])
        p_up = float(probs[bundle.class_index_map["UP"]])

        last_z = normed[-1]
        top_k = max(1, int(self.config.top_drivers_count))
        top_idx = np.argsort(np.abs(last_z))[::-1][:top_k]
        driver_str = ", ".join(
            f"{bundle.feature_columns[i]} (z={last_z[i]:+.1f})"
            for i in top_idx
            if abs(last_z[i]) > 0.1
        ) or "n/a"

        return (p_down, p_flat, p_up), driver_str

    # ------------------------------------------------------------------
    # 3. Confidence Gating & TreeSHAP Attribution
    # ------------------------------------------------------------------

    def _classify_confidence(self, p_up: float, p_flat: float, p_down: float) -> tuple[str, str]:
        cfg = self.config
        best_dir_prob = max(p_up, p_down)
        best_dir_class = "UP" if p_up >= p_down else "DOWN"
        margin = abs(p_up - p_down)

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
        boosters: list[Any] = []
        cal_list = getattr(model, "calibrated_classifiers_", None)
        if cal_list:
            for cal in cal_list:
                est = getattr(cal, "estimator", None) or getattr(cal, "base_estimator", None)
                booster = getattr(est, "booster_", None)
                if booster is not None:
                    boosters.append(booster)
            return boosters
        direct_booster = getattr(model, "booster_", None)
        if direct_booster is not None:
            boosters.append(direct_booster)
        return boosters

    def _compute_lgbm_driver(
        self,
        bundle: _LoadedLGBMBundle,
        x_frame: pd.DataFrame,
        target_class_idx: int,
    ) -> str:
        n_features = len(bundle.feature_columns)
        n_classes = len(bundle.class_index_map)
        boosters = self._extract_lgbm_boosters(bundle.model)

        if boosters:
            contrib_rows: list[np.ndarray] = []
            for booster in boosters:
                try:
                    arr = np.asarray(booster.predict(x_frame, pred_contrib=True), dtype=np.float64)
                    if arr.ndim == 2 and arr.shape[1] == n_classes * (n_features + 1):
                        arr = arr.reshape(arr.shape[0], n_classes, n_features + 1)
                        contrib_rows.append(arr[0, target_class_idx, :n_features])
                    elif arr.ndim == 3 and arr.shape[1] == n_classes:
                        contrib_rows.append(arr[0, target_class_idx, :n_features])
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

        return "n/a"

    # ------------------------------------------------------------------
    # 4. Unified Inference Entry Point & Pool Radar Scanner
    # ------------------------------------------------------------------

    def predict_bar(
        self,
        symbol: str,
        bar_ts: datetime,
        persist: bool = True,
    ) -> Optional[dict[str, Any]]:
        sym = symbol.upper()
        started = time.perf_counter()
        backend = self.config.model_backend.lower()

        if sym not in self.target_symbols:
            self.target_symbols.append(sym)

        if self.config.auto_reload_models or (
            sym not in self._lgbm_bundles and sym not in self._ssm_bundles
        ):
            self.load_model(sym, force=False)

        lgbm_bundle = self._lgbm_bundles.get(sym) if backend in ("auto", "lgbm", "ensemble") else None
        ssm_bundle = self._ssm_bundles.get(sym) if backend in ("auto", "ssm", "ensemble") else None

        if lgbm_bundle is None and ssm_bundle is None:
            logger.warning("Skipping prediction for %s @ %s: no trained model artifact available.", sym, bar_ts)
            return None

        bar_start_utc = _ensure_utc(bar_ts)
        as_of = bar_start_utc + timedelta(minutes=self.config.bar_duration_minutes)

        needed_bars = max(self.config.bars_lookback, (ssm_bundle.seq_len + 40) if ssm_bundle else 0)
        target_bars = self.storage.get_recent_bars(sym, limit=needed_bars)
        if target_bars.empty:
            return None

        target_bars["ts"] = pd.to_datetime(target_bars["ts"], utc=True)
        target_bars = target_bars.loc[target_bars["ts"] <= pd.Timestamp(bar_start_utc)]
        if target_bars.empty:
            return None

        bench_bars: dict[str, pd.DataFrame] = {}
        for bench in self.config.benchmark_symbols:
            b_sym = bench.upper()
            if b_sym == sym:
                continue
            b_df = self.storage.get_recent_bars(b_sym, limit=needed_bars)
            if not b_df.empty:
                b_df["ts"] = pd.to_datetime(b_df["ts"], utc=True)
                b_df = b_df.loc[b_df["ts"] <= pd.Timestamp(bar_start_utc)]
            bench_bars[b_sym] = b_df

        social_df = self.storage.get_latest_social_metrics(
            sym, as_of=as_of, lookback_hours=self.config.social_lookback_hours
        )
        dossier = self.storage.get_latest_dossier(sym, as_of=as_of)

        lgbm_probs: Optional[tuple[float, float, float]] = None
        lgbm_x_frame: Optional[pd.DataFrame] = None
        ssm_probs: Optional[tuple[float, float, float]] = None
        ssm_driver = "n/a"

        if lgbm_bundle is not None:
            sentiment_feats = self._fetch_sentiment_features(sym, as_of=as_of)
            lgbm_probs, lgbm_x_frame = self._predict_lgbm(
                lgbm_bundle, target_bars, bench_bars, sentiment_feats, social_df, dossier, as_of
            )

        if ssm_bundle is not None:
            ssm_probs, ssm_driver = self._predict_ssm(
                ssm_bundle, sym, target_bars, bench_bars, social_df, dossier, as_of
            )

        if lgbm_probs is not None and ssm_probs is not None:
            w_ssm = max(0.0, min(1.0, float(self.config.ensemble_ssm_weight)))
            w_lgbm = 1.0 - w_ssm
            p_down = w_lgbm * lgbm_probs[0] + w_ssm * ssm_probs[0]
            p_flat = w_lgbm * lgbm_probs[1] + w_ssm * ssm_probs[1]
            p_up = w_lgbm * lgbm_probs[2] + w_ssm * ssm_probs[2]
            model_version = f"ens({lgbm_bundle.model_version}+{ssm_bundle.model_version})"
        elif ssm_probs is not None:
            p_down, p_flat, p_up = ssm_probs
            model_version = ssm_bundle.model_version  # type: ignore[union-attr]
        else:
            p_down, p_flat, p_up = lgbm_probs  # type: ignore[misc]
            model_version = lgbm_bundle.model_version  # type: ignore[union-attr]

        total_p = p_down + p_flat + p_up
        if total_p > 0:
            p_down, p_flat, p_up = p_down / total_p, p_flat / total_p, p_up / total_p

        predicted_class, confidence_tier = self._classify_confidence(p_up, p_flat, p_down)
        driver_class = predicted_class if predicted_class != "FLAT" else ("UP" if p_up >= p_down else "DOWN")

        if lgbm_bundle is not None and lgbm_x_frame is not None:
            top_driver = self._compute_lgbm_driver(
                lgbm_bundle, lgbm_x_frame, lgbm_bundle.class_index_map[driver_class]
            )
        else:
            top_driver = ssm_driver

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
                model_version=model_version,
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
            "model_version": model_version,
            "latency_ms": round(latency_ms, 2),
            "macro_bias": float(dossier["macro_bias"]) if dossier else 0.0,
        }

        logger.info(
            "5m Prediction | %s @ %s | %s [%s] | Up=%.1f%% Flat=%.1f%% Down=%.1f%% | %s | %.1fms",
            sym,
            bar_start_utc.strftime("%H:%M UTC"),
            predicted_class,
            confidence_tier,
            p_up * 100.0,
            p_flat * 100.0,
            p_down * 100.0,
            model_version,
            latency_ms,
        )
        return result

    async def handle_bar_close(
        self,
        symbol: str,
        bar_dict: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        sym = symbol.upper()
        if sym not in self.target_symbols:
            return None

        try:
            await asyncio.to_thread(
                self.storage.grade_predictions_for_symbol,
                sym,
                self.feature_config.dead_zone_atr_mult,
                self.feature_config.min_dead_zone_pct,
                self.feature_config.max_label_gap_minutes,
            )
        except Exception as exc:
            logger.debug("Outcome grading skipped for %s: %s", sym, exc)

        result = await asyncio.to_thread(self.predict_bar, sym, bar_dict["ts"], True)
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

    def scan_pool_signals(
        self,
        symbols: Sequence[str],
        persist: bool = True,
        top_n: int = 5,
    ) -> list[dict[str, Any]]:
        """Grade & score the latest 5m bar across the full multi-ticker pool for the Radar."""
        results: list[dict[str, Any]] = []
        tier_rank = {"HIGH": 3, "MODERATE": 2, "LOW": 1}

        for raw_sym in symbols:
            sym = raw_sym.strip().upper()
            if not sym:
                continue
            try:
                if sym not in self.target_symbols:
                    self.target_symbols.append(sym)
                self.load_model(sym, force=False)

                self.storage.grade_predictions_for_symbol(
                    sym,
                    dead_zone_atr_mult=self.feature_config.dead_zone_atr_mult,
                    min_dead_zone_pct=self.feature_config.min_dead_zone_pct,
                    max_gap_minutes=self.feature_config.max_label_gap_minutes,
                )
                bars = self.storage.get_recent_bars(sym, limit=3)
                if bars.empty:
                    continue
                latest_ts = pd.to_datetime(bars.iloc[-1]["ts"], utc=True).to_pydatetime()

                existing = self.storage.get_recent_predictions(sym, limit=1)
                if not existing.empty:
                    prev_ts = pd.to_datetime(existing.iloc[0]["bar_ts"], utc=True).to_pydatetime()
                    if prev_ts == latest_ts:
                        results.append(existing.iloc[0].to_dict())
                        continue

                pred = self.predict_bar(sym, latest_ts, persist=persist)
                if pred is not None:
                    results.append(pred)
            except Exception as exc:
                logger.debug("Radar scan skipped %s: %s", sym, exc)

        results.sort(
            key=lambda r: (
                tier_rank.get(str(r.get("confidence_tier", "LOW")).upper(), 0),
                max(float(r.get("p_up", 0.0)), float(r.get("p_down", 0.0))),
            ),
            reverse=True,
        )
        return results[:top_n]