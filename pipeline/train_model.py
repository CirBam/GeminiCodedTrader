"""Offline purged walk-forward LightGBM trainer & probability calibrator."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from data.storage import StorageManager
from pipeline.feature_builder import (
    FeatureConfig,
    build_training_dataset,
    get_feature_columns,
)

logger = logging.getLogger(__name__)

CANONICAL_CLASS_ORDER = (-1, 0, 1)
CLASS_MAPPING = {-1: "DOWN", 0: "FLAT", 1: "UP"}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class TrainingConfig:
    """Hyperparameters, walk-forward layout, and calibration settings."""

    duckdb_path: Path = Path("data/store/market_state.duckdb")
    lancedb_dir: Path = Path("data/store/lancedb")
    model_dir: Path = Path("models")
    benchmark_symbols: tuple[str, ...] = ("SPY", "QQQ")

    # Purged expanding walk-forward layout
    n_splits: int = 5
    min_train_fraction: float = 0.45
    calibration_fraction: float = 0.12     # Fraction of pre-test window used for calibration
    embargo_bars: int = 12                 # 12 x 5m = 60 min purge gap between adjacent windows
    min_fold_rows: int = 150

    # Calibration & confidence gate mirrors engines/predictor.py
    calibration_method: str = "sigmoid"    # "sigmoid" (Platt) or "isotonic"
    final_calibration_folds: int = 3       # Expanding tail folds for final production bundle
    moderate_confidence_threshold: float = 0.52
    high_confidence_threshold: float = 0.60
    min_directional_margin: float = 0.04

    # Regularized LightGBM hyperparameters tuned for noisy 5m equity bars
    n_estimators: int = 450
    min_estimators: int = 40
    early_stopping_rounds: int = 40
    learning_rate: float = 0.03
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 60
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.75
    reg_alpha: float = 0.5
    reg_lambda: float = 2.0
    n_jobs: int = 8                        # Optimal physical core count on Ryzen 7 7700X
    random_state: int = 42


# ----------------------------------------------------------------------
# 1. Historical Data Loading (DuckDB -> Training DataFrame)
# ----------------------------------------------------------------------


def _load_auxiliary_tables(
    storage: StorageManager,
    symbol: str,
    start_ts: Optional[datetime] = None,
    end_ts: Optional[datetime] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read full historical sentiment, social, and dossier records for `symbol`."""
    sym = symbol.upper()
    cur = storage._get_cursor()

    def _query_table(table: str, ts_col: str, cols: str) -> pd.DataFrame:
        clauses = ["symbol = ?"]
        params: list[Any] = [sym]
        if start_ts is not None:
            clauses.append(f"{ts_col} >= ?")
            params.append(start_ts)
        if end_ts is not None:
            clauses.append(f"{ts_col} <= ?")
            params.append(end_ts)
        sql = f"SELECT {cols} FROM {table} WHERE {' AND '.join(clauses)} ORDER BY {ts_col} ASC"
        return cur.execute(sql, params).df()

    sentiment_df = _query_table(
        "sentiment_events",
        "published_at",
        "event_id, symbol, source, published_at, headline, p_pos, p_neg, p_neu, polarity",
    )
    social_df = _query_table(
        "social_metrics",
        "ts",
        "symbol, ts, source, mentions, rank, upvotes",
    )
    dossiers_df = _query_table(
        "dossier_snapshots",
        "generated_at",
        "symbol, generated_at, macro_bias",
    )
    return sentiment_df, social_df, dossiers_df


def load_symbol_training_frame(
    storage: StorageManager,
    symbol: str,
    feature_config: FeatureConfig,
    start_ts: Optional[datetime] = None,
    end_ts: Optional[datetime] = None,
) -> pd.DataFrame:
    """Assemble a complete leak-free labeled dataset for one symbol from DuckDB."""
    sym = symbol.upper()
    target_bars = storage.get_bars_range(sym, start_ts=start_ts, end_ts=end_ts)
    if target_bars.empty:
        raise ValueError(
            f"No 5-minute bars found in DuckDB for {sym}. "
            f"Run with --backfill-days or run MarketFeedManager.backfill_massive_history() first."
        )

    bench_bars: dict[str, pd.DataFrame] = {}
    for bench in feature_config.benchmark_symbols:
        b_sym = bench.upper()
        if b_sym == sym:
            continue
        b_df = storage.get_bars_range(b_sym, start_ts=start_ts, end_ts=end_ts)
        if b_df.empty:
            logger.warning("No benchmark bars found for %s; benchmark features will default to 0.", b_sym)
        bench_bars[b_sym] = b_df

    sentiment_df, social_df, dossiers_df = _load_auxiliary_tables(
        storage=storage,
        symbol=sym,
        start_ts=start_ts,
        end_ts=end_ts,
    )

    dataset = build_training_dataset(
        target_bars=target_bars,
        benchmark_bars=bench_bars,
        sentiment_df=sentiment_df,
        social_df=social_df,
        dossiers_df=dossiers_df,
        config=feature_config,
        drop_unlabeled=True,
    )
    dataset["symbol"] = sym
    logger.info(
        "Built training frame for %s: %d labeled rows (%s -> %s) | news=%d social=%d dossiers=%d",
        sym,
        len(dataset),
        dataset["ts"].min().strftime("%Y-%m-%d") if not dataset.empty else "n/a",
        dataset["ts"].max().strftime("%Y-%m-%d") if not dataset.empty else "n/a",
        len(sentiment_df),
        len(social_df),
        len(dossiers_df),
    )
    return dataset


# ----------------------------------------------------------------------
# 2. Purged Expanding-Window Splits & Model Construction
# ----------------------------------------------------------------------


def _make_lgbm(cfg: TrainingConfig, n_estimators: Optional[int] = None) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=int(n_estimators or cfg.n_estimators),
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        max_depth=cfg.max_depth,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        subsample_freq=cfg.subsample_freq,
        colsample_bytree=cfg.colsample_bytree,
        reg_alpha=cfg.reg_alpha,
        reg_lambda=cfg.reg_lambda,
        n_jobs=cfg.n_jobs,
        random_state=cfg.random_state,
        verbose=-1,
    )


def _find_optimal_trees(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cfg: TrainingConfig,
) -> int:
    """Estimate optimal n_estimators on a strictly chronological inner split."""
    n = len(X_train)
    val_size = max(int(n * 0.15), 80)
    fit_end = n - val_size - cfg.embargo_bars
    if fit_end < cfg.min_fold_rows:
        return cfg.n_estimators

    y_fit = y_train[:fit_end]
    y_val = y_train[fit_end + cfg.embargo_bars :]
    if len(np.unique(y_fit)) < 3 or len(np.unique(y_val)) < 3:
        return cfg.n_estimators

    probe = _make_lgbm(cfg, n_estimators=cfg.n_estimators)
    probe.fit(
        X_train.iloc[:fit_end],
        y_fit,
        eval_set=[(X_train.iloc[fit_end + cfg.embargo_bars :], y_val)],
        callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
    )
    best_iter = int(getattr(probe, "best_iteration_", 0) or cfg.n_estimators)
    return max(cfg.min_estimators, min(cfg.n_estimators, best_iter))


def generate_walk_forward_splits(
    n_rows: int,
    cfg: TrainingConfig,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate expanding chronological `(train_idx, cal_idx, test_idx)` splits with embargoes."""
    emb = max(0, int(cfg.embargo_bars))
    first_test_start = int(n_rows * cfg.min_train_fraction)
    remaining = n_rows - first_test_start
    test_size = remaining // max(1, cfg.n_splits)

    if test_size < cfg.min_fold_rows:
        raise ValueError(
            f"Not enough rows ({n_rows}) for {cfg.n_splits} walk-forward folds "
            f"(each test fold would have only {test_size} rows; min={cfg.min_fold_rows})."
        )

    splits: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fold in range(cfg.n_splits):
        test_start = first_test_start + fold * test_size
        test_end = n_rows if fold == cfg.n_splits - 1 else (test_start + test_size)

        cal_end = test_start - emb
        cal_size = max(int(cal_end * cfg.calibration_fraction), cfg.min_fold_rows)
        cal_start = cal_end - cal_size
        train_end = cal_start - emb

        if train_end < cfg.min_fold_rows or cal_start >= cal_end:
            logger.warning("Skipping walk-forward fold %d (insufficient pre-test history).", fold + 1)
            continue

        train_idx = np.arange(0, train_end, dtype=np.int64)
        cal_idx = np.arange(cal_start, cal_end, dtype=np.int64)
        test_idx = np.arange(test_start, test_end, dtype=np.int64)
        splits.append((train_idx, cal_idx, test_idx))

    if not splits:
        raise ValueError("Failed to construct any valid purged walk-forward folds.")
    return splits


def _build_final_calibration_cv(
    n_rows: int,
    y: np.ndarray,
    cfg: TrainingConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build 1..K expanding chronological `(train_idx, cal_idx)` folds on the tail of the dataset."""
    emb = max(0, int(cfg.embargo_bars))
    tail_size = max(int(n_rows * max(cfg.calibration_fraction, 0.15)), cfg.min_fold_rows)
    n_folds = max(1, int(cfg.final_calibration_folds))
    block_size = tail_size // n_folds

    if block_size < 100:
        n_folds = 1
        block_size = tail_size

    tail_start = n_rows - (block_size * n_folds)
    cv_splits: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(n_folds):
        cal_start = tail_start + k * block_size
        cal_end = n_rows if k == n_folds - 1 else (cal_start + block_size)
        train_end = cal_start - emb
        if train_end < cfg.min_fold_rows:
            continue

        tr = np.arange(0, train_end, dtype=np.int64)
        ca = np.arange(cal_start, cal_end, dtype=np.int64)
        if len(np.unique(y[tr])) == 3 and len(np.unique(y[ca])) == 3:
            cv_splits.append((tr, ca))

    # Fallback to a single 80/20 chronological split if tail folds lacked a rare class.
    if not cv_splits:
        cal_start = int(n_rows * 0.80)
        train_end = max(1, cal_start - emb)
        cv_splits = [
            (
                np.arange(0, train_end, dtype=np.int64),
                np.arange(cal_start, n_rows, dtype=np.int64),
            )
        ]
    return cv_splits


# ----------------------------------------------------------------------
# 3. Calibration & Confidence-Tier Evaluation Metrics
# ----------------------------------------------------------------------


def _compute_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error (lower is better)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true_idx).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true_idx))
    for i in range(n_bins):
        mask = (
            (confidences >= edges[i]) & (confidences <= edges[i + 1])
            if i == n_bins - 1
            else (confidences >= edges[i]) & (confidences < edges[i + 1])
        )
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def _evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: Sequence[int],
    fwd_ret: np.ndarray,
    cfg: TrainingConfig,
    train_class_priors: np.ndarray,
) -> dict[str, Any]:
    """Compute probability calibration metrics and confidence-tier hit rates."""
    cls_list = [int(c) for c in classes]
    idx_down = cls_list.index(-1)
    idx_flat = cls_list.index(0)
    idx_up = cls_list.index(1)

    p_down = probs[:, idx_down]
    p_flat = probs[:, idx_flat]
    p_up = probs[:, idx_up]

    # Map y_true values {-1, 0, 1} into column indices of `probs`.
    cls_to_idx = {c: i for i, c in enumerate(cls_list)}
    y_idx = np.array([cls_to_idx[int(v)] for v in y_true], dtype=np.int64)

    # Multi-class Log Loss & Brier Score vs. constant training-prior baseline.
    ll = float(log_loss(y_true, probs, labels=cls_list))
    baseline_probs = np.tile(train_class_priors, (len(y_true), 1))
    ll_baseline = float(log_loss(y_true, baseline_probs, labels=cls_list))

    y_onehot = np.eye(len(cls_list), dtype=np.float64)[y_idx]
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))
    ece = _compute_ece(y_idx, probs, n_bins=10)

    pred_raw = np.array([cls_list[i] for i in np.argmax(probs, axis=1)], dtype=np.int64)
    bal_acc = float(balanced_accuracy_score(y_true, pred_raw))
    macro_f1 = float(f1_score(y_true, pred_raw, average="macro", zero_division=0))

    # Apply the exact same confidence gates used live in engines/predictor.py.
    best_dir_p = np.maximum(p_up, p_down)
    best_dir_cls = np.where(p_up >= p_down, 1, -1)
    margin = np.abs(p_up - p_down)

    is_actionable = (
        (best_dir_p > p_flat)
        & (best_dir_p >= cfg.moderate_confidence_threshold)
        & (margin >= cfg.min_directional_margin)
    )
    is_high = is_actionable & (best_dir_p >= cfg.high_confidence_threshold)
    is_mod = is_actionable & (~is_high)

    def _tier_stats(mask: np.ndarray) -> dict[str, Any]:
        count = int(np.sum(mask))
        coverage = float(count / len(y_true)) if len(y_true) else 0.0
        if count == 0:
            return {
                "count": 0,
                "coverage_pct": 0.0,
                "exact_class_hit_rate": None,
                "directional_sign_hit_rate": None,
                "mean_signed_5m_bps": None,
            }
        exact_hit = float(np.mean(best_dir_cls[mask] == y_true[mask]))
        signed_ret = best_dir_cls[mask] * fwd_ret[mask]
        sign_hit = float(np.mean(signed_ret > 0.0))
        mean_bps = float(np.nanmean(signed_ret) * 10_000.0)
        return {
            "count": count,
            "coverage_pct": round(coverage * 100.0, 2),
            "exact_class_hit_rate": round(exact_hit, 4),
            "directional_sign_hit_rate": round(sign_hit, 4),
            "mean_signed_5m_bps": round(mean_bps, 2),
        }

    return {
        "rows": int(len(y_true)),
        "log_loss": round(ll, 5),
        "baseline_log_loss": round(ll_baseline, 5),
        "log_loss_skill": round(1.0 - (ll / ll_baseline), 5) if ll_baseline > 0 else 0.0,
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "tier_moderate": _tier_stats(is_mod),
        "tier_high": _tier_stats(is_high),
        "tier_all_actionable": _tier_stats(is_actionable),
    }


def _extract_feature_importances(
    calibrated_model: CalibratedClassifierCV,
    feature_columns: list[str],
) -> dict[str, float]:
    """Average normalized LightGBM gain importances across calibrated fold estimators."""
    gains: list[np.ndarray] = []
    for cal in getattr(calibrated_model, "calibrated_classifiers_", []):
        est = getattr(cal, "estimator", None)
        booster = getattr(est, "booster_", None)
        if booster is not None:
            g = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
            total = g.sum()
            if total > 0:
                gains.append(g / total)

    if not gains:
        return {}
    mean_gain = np.mean(np.vstack(gains), axis=0)
    pairs = sorted(
        zip(feature_columns, mean_gain.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    return {k: round(float(v), 6) for k, v in pairs}


# ----------------------------------------------------------------------
# 4. End-to-End Walk-Forward Validation + Production Model Training
# ----------------------------------------------------------------------


def train_and_save_model(
    dataset: pd.DataFrame,
    artifact_name: str,
    feature_config: FeatureConfig,
    train_config: TrainingConfig,
) -> tuple[Path, dict[str, Any]]:
    """Run purged walk-forward validation, fit final calibrated bundle, and save atomically."""
    started = time.perf_counter()
    df = dataset.sort_values("ts").reset_index(drop=True)
    feature_cols = get_feature_columns(feature_config)

    X = df[feature_cols].astype(np.float64)
    y = df["target"].to_numpy(dtype=np.int64)
    fwd_ret = df["fwd_ret_5m"].to_numpy(dtype=np.float64)

    class_counts = {CLASS_MAPPING[c]: int(np.sum(y == c)) for c in CANONICAL_CLASS_ORDER}
    logger.info(
        "Training '%s' on %d rows (%d features) | Class balance: %s",
        artifact_name,
        len(df),
        len(feature_cols),
        class_counts,
    )

    # --- Phase A: Purged Expanding Walk-Forward Validation ---
    splits = generate_walk_forward_splits(len(df), train_config)
    fold_reports: list[dict[str, Any]] = []
    optimal_trees_per_fold: list[int] = []

    oos_y_parts: list[np.ndarray] = []
    oos_prob_parts: list[np.ndarray] = []
    oos_ret_parts: list[np.ndarray] = []
    oos_priors_parts: list[np.ndarray] = []
    canonical_classes_arr = np.array(CANONICAL_CLASS_ORDER, dtype=np.int64)

    for fold_num, (train_idx, cal_idx, test_idx) in enumerate(splits, start=1):
        y_tr = y[train_idx]
        y_ca = y[cal_idx]
        y_te = y[test_idx]

        if len(np.unique(y_tr)) < 3 or len(np.unique(y_ca)) < 3:
            logger.warning(
                "Fold %d skipped: missing at least one class in train or calibration window.",
                fold_num,
            )
            continue

        # 1. Estimate optimal tree count using inner chronological split inside `train_idx`.
        best_trees = _find_optimal_trees(X.iloc[train_idx], y_tr, train_config)
        optimal_trees_per_fold.append(best_trees)

        # 2. Fit base LGBM on `train_idx` and calibrate strictly on `cal_idx`.
        cal_end = int(cal_idx[-1]) + 1
        X_pre = X.iloc[:cal_end]
        y_pre = y[:cal_end]

        base_est = _make_lgbm(train_config, n_estimators=best_trees)
        cal_clf = CalibratedClassifierCV(
            estimator=base_est,
            method=train_config.calibration_method,
            cv=[(train_idx, cal_idx)],
        )
        cal_clf.fit(X_pre, y_pre)

        # 3. Evaluate strictly out-of-sample on `test_idx`.
        probs_te = cal_clf.predict_proba(X.iloc[test_idx])
        cls_order = [int(c) for c in cal_clf.classes_]
        # Align probability columns to (-1, 0, 1) for cross-fold aggregation.
        col_perm = [cls_order.index(c) for c in CANONICAL_CLASS_ORDER]
        probs_aligned = probs_te[:, col_perm]

        train_priors = np.array(
            [np.mean(y_pre == c) for c in CANONICAL_CLASS_ORDER], dtype=np.float64
        )
        fold_metrics = _evaluate_predictions(
            y_true=y_te,
            probs=probs_aligned,
            classes=CANONICAL_CLASS_ORDER,
            fwd_ret=fwd_ret[test_idx],
            cfg=train_config,
            train_class_priors=train_priors,
        )
        fold_metrics["fold"] = fold_num
        fold_metrics["best_trees"] = best_trees
        fold_metrics["test_start"] = df["ts"].iloc[test_idx[0]].isoformat()
        fold_metrics["test_end"] = df["ts"].iloc[test_idx[-1]].isoformat()
        fold_reports.append(fold_metrics)

        oos_y_parts.append(y_te)
        oos_prob_parts.append(probs_aligned)
        oos_ret_parts.append(fwd_ret[test_idx])
        oos_priors_parts.append(np.tile(train_priors, (len(y_te), 1)))

        logger.info(
            "Fold %d/%d | trees=%d | log_loss=%.4f (skill=%+.3f) | brier=%.4f | ECE=%.4f | "
            "HIGH calls=%d (dir_hit=%s) | MOD calls=%d (dir_hit=%s)",
            fold_num,
            len(splits),
            best_trees,
            fold_metrics["log_loss"],
            fold_metrics["log_loss_skill"],
            fold_metrics["brier_score"],
            fold_metrics["ece"],
            fold_metrics["tier_high"]["count"],
            fold_metrics["tier_high"]["directional_sign_hit_rate"],
            fold_metrics["tier_moderate"]["count"],
            fold_metrics["tier_moderate"]["directional_sign_hit_rate"],
        )

    if not oos_y_parts:
        raise RuntimeError("No valid walk-forward folds completed; check data coverage.")

    # Aggregate out-of-sample metrics across all walk-forward test windows.
    all_oos_y = np.concatenate(oos_y_parts)
    all_oos_probs = np.vstack(oos_prob_parts)
    all_oos_ret = np.concatenate(oos_ret_parts)
    mean_priors = np.mean(np.vstack(oos_priors_parts), axis=0)

    aggregate_oos = _evaluate_predictions(
        y_true=all_oos_y,
        probs=all_oos_probs,
        classes=canonical_classes_arr,
        fwd_ret=all_oos_ret,
        cfg=train_config,
        train_class_priors=mean_priors,
    )

    # --- Phase B: Refit Production Calibrated Model on Full History ---
    final_trees = (
        int(round(float(np.median(optimal_trees_per_fold))))
        if optimal_trees_per_fold
        else train_config.n_estimators
    )
    final_cv = _build_final_calibration_cv(len(df), y, train_config)
    logger.info(
        "Refitting final calibrated bundle '%s' (n_estimators=%d, cal_folds=%d, method=%s)...",
        artifact_name,
        final_trees,
        len(final_cv),
        train_config.calibration_method,
    )

    final_base = _make_lgbm(train_config, n_estimators=final_trees)
    final_model = CalibratedClassifierCV(
        estimator=final_base,
        method=train_config.calibration_method,
        cv=final_cv,
    )
    final_model.fit(X, y)

    # Compute medians for NaN fallback during live inference and gain importances for audit.
    medians = {
        col: float(X[col].median()) if pd.notna(X[col].median()) else 0.0
        for col in feature_cols
    }
    importances = _extract_feature_importances(final_model, feature_cols)
    top_10_features = list(importances.items())[:10]

    trained_at = _utc_now()
    version_tag = f"{artifact_name}_{trained_at.strftime('%Y%m%d_%H%M%S')}"
    elapsed_s = round(time.perf_counter() - started, 2)

    walk_forward_summary = {
        "artifact_name": artifact_name,
        "model_version": version_tag,
        "trained_at": trained_at.isoformat(),
        "elapsed_seconds": elapsed_s,
        "total_rows": int(len(df)),
        "class_counts": class_counts,
        "final_n_estimators": final_trees,
        "final_calibration_folds": len(final_cv),
        "calibration_method": train_config.calibration_method,
        "aggregate_oos": aggregate_oos,
        "folds": fold_reports,
        "top_10_features": top_10_features,
    }

    # --- Phase C: Atomic Artifact Serialization (Safe for Live Hot-Reload) ---
    model_dir = Path(train_config.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{artifact_name}.joblib"
    tmp_path = model_dir / f".{artifact_name}.joblib.tmp"

    bundle = {
        "model": final_model,
        "feature_columns": feature_cols,
        "class_mapping": CLASS_MAPPING,
        "model_version": version_tag,
        "trained_at": trained_at.isoformat(),
        "feature_medians": medians,
        "feature_importances": importances,
        "walk_forward_metrics": walk_forward_summary,
        "feature_config": asdict(feature_config),
    }
    joblib.dump(bundle, tmp_path, compress=3)
    os.replace(tmp_path, artifact_path)

    metrics_path = model_dir / f"{artifact_name}_metrics.json"
    metrics_path.write_text(json.dumps(walk_forward_summary, indent=2), encoding="utf-8")

    logger.info(
        "Saved artifact -> %s (%.2fs) | OOS LogLoss=%.4f (skill=%+.3f) | Brier=%.4f | "
        "Top features: %s",
        artifact_path,
        elapsed_s,
        aggregate_oos["log_loss"],
        aggregate_oos["log_loss_skill"],
        aggregate_oos["brier_score"],
        ", ".join(f"{k}={v:.3f}" for k, v in top_10_features[:5]),
    )
    return artifact_path, walk_forward_summary


# ----------------------------------------------------------------------
# 5. CLI Entry Point & Synthetic Smoke Test (PyCharm Run Configuration)
# ----------------------------------------------------------------------


def _run_synthetic_smoke_test() -> None:
    """Verify full walk-forward training, atomic save, and FiveMinutePredictor reload."""
    from engines.predictor import FiveMinutePredictor, PredictorConfig

    rng = np.random.default_rng(123)
    n_bars = 2400
    start_dt = datetime(2026, 6, 1, 13, 30, tzinfo=timezone.utc)
    ts_list = [start_dt + timedelta(minutes=5 * i) for i in range(n_bars)]

    def _synth_bars(sym: str, base: float, signal: np.ndarray) -> pd.DataFrame:
        noise = rng.normal(0.0, 0.0022, size=n_bars)
        rets = np.concatenate([[0.0], 0.0014 * signal[:-1] + noise[1:]])
        closes = base * np.exp(np.cumsum(rets))
        opens = np.concatenate([[base], closes[:-1]])
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.0002, 0.0018, size=n_bars))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.0002, 0.0018, size=n_bars))
        vols = rng.integers(80_000, 600_000, size=n_bars).astype(float)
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

    latent_sig = rng.choice([-1.0, 0.0, 1.0], size=n_bars, p=[0.2, 0.6, 0.2])
    nvda_bars = _synth_bars("NVDA", 140.0, latent_sig)
    spy_bars = _synth_bars("SPY", 600.0, np.zeros(n_bars))
    qqq_bars = _synth_bars("QQQ", 515.0, np.zeros(n_bars))

    # Create synthetic headlines aligned with latent_sig spikes so sentiment features carry signal.
    news_rows = [
        {
            "published_at": ts_list[i] + timedelta(minutes=2),
            "polarity": float(np.clip(latent_sig[i] * 0.85 + rng.normal(0, 0.1), -1.0, 1.0)),
        }
        for i in range(n_bars)
        if latent_sig[i] != 0.0 and rng.random() < 0.45
    ]

    feat_cfg = FeatureConfig()
    dataset = build_training_dataset(
        target_bars=nvda_bars,
        benchmark_bars={"SPY": spy_bars, "QQQ": qqq_bars},
        sentiment_df=pd.DataFrame(news_rows),
        config=feat_cfg,
        drop_unlabeled=True,
    )

    test_dir = Path("data/store_smoke_test")
    train_cfg = TrainingConfig(
        model_dir=test_dir / "models",
        n_splits=3,
        n_estimators=120,
        embargo_bars=6,
    )
    artifact_path, report = train_and_save_model(
        dataset=dataset,
        artifact_name="nvda_lgbm_5m",
        feature_config=feat_cfg,
        train_config=train_cfg,
    )
    print("\n--- Walk-Forward Aggregate OOS Summary ---")
    print(json.dumps(report["aggregate_oos"], indent=2))

    # Verify FiveMinutePredictor loads and predicts cleanly from the newly saved bundle.
    with StorageManager(
        duckdb_path=test_dir / "train_reload_test.duckdb",
        lancedb_dir=test_dir / "train_reload_lancedb",
        embedding_dim=4,
    ) as store:
        store.upsert_bars_5m(nvda_bars.tail(160))
        store.upsert_bars_5m(spy_bars.tail(160))
        store.upsert_bars_5m(qqq_bars.tail(160))

        predictor = FiveMinutePredictor(
            storage=store,
            target_symbols=["NVDA"],
            config=PredictorConfig(model_dir=train_cfg.model_dir),
        )
        pred = predictor.predict_bar("NVDA", bar_ts=ts_list[-1], persist=True)
        print("\n--- Live Reload Prediction Check ---")
        print(pred)
        assert artifact_path.is_file() and pred is not None
        print("PASS: Trainer artifact verified end-to-end with FiveMinutePredictor.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Purged walk-forward trainer for calibrated 5-minute LightGBM stock predictor."
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["NVDA"],
        help="Target stock ticker(s) to train (e.g., --symbols NVDA MSFT).",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["SPY", "QQQ"],
        help="Benchmark index ETFs included in feature alignment.",
    )
    parser.add_argument(
        "--duckdb-path",
        default="data/store/market_state.duckdb",
        help="Path to local DuckDB database.",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory where .joblib artifacts and metrics JSON reports are saved.",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help="Optional: backfill N days of 5m history from Massive before training (requires MASSIVE_API_KEY).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of purged expanding walk-forward folds.",
    )
    parser.add_argument(
        "--calibration",
        choices=["sigmoid", "isotonic"],
        default="sigmoid",
        help="Probability calibration method (sigmoid=Platt scaling recommended for 5m data).",
    )
    parser.add_argument(
        "--global-model",
        action="store_true",
        help="Also train a pooled global_lgbm_5m.joblib across all provided --symbols.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast offline synthetic training + reload verification test.",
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

    symbols = sorted({s.upper() for s in args.symbols})
    benchmarks = tuple(b.upper() for b in args.benchmarks)

    feat_cfg = FeatureConfig(benchmark_symbols=benchmarks)
    train_cfg = TrainingConfig(
        duckdb_path=Path(args.duckdb_path),
        model_dir=Path(args.model_dir),
        benchmark_symbols=benchmarks,
        n_splits=args.n_splits,
        calibration_method=args.calibration,
    )

    with StorageManager(
        duckdb_path=train_cfg.duckdb_path,
        lancedb_dir=train_cfg.lancedb_dir,
    ) as store:
        if args.backfill_days > 0:
            from data.market_feed import MarketFeedManager

            alpaca_key = os.getenv("ALPACA_API_KEY", "")
            alpaca_secret = os.getenv("ALPACA_SECRET_KEY", "")
            massive_key = os.getenv("MASSIVE_API_KEY")
            if not massive_key:
                raise ValueError("MASSIVE_API_KEY must be set in .env when using --backfill-days.")

            all_syms = sorted(set(symbols) | set(benchmarks))
            start_date = (_utc_now().date() - timedelta(days=args.backfill_days)).isoformat()
            feed = MarketFeedManager(
                storage=store,
                symbols=all_syms,
                alpaca_api_key=alpaca_key,
                alpaca_secret_key=alpaca_secret,
                massive_api_key=massive_key,
            )
            feed.backfill_massive_history(symbols=all_syms, start_date=start_date)

        pooled_frames: list[pd.DataFrame] = []
        for sym in symbols:
            ds = load_symbol_training_frame(
                storage=store,
                symbol=sym,
                feature_config=feat_cfg,
            )
            pooled_frames.append(ds)
            train_and_save_model(
                dataset=ds,
                artifact_name=f"{sym.lower()}_lgbm_5m",
                feature_config=feat_cfg,
                train_config=train_cfg,
            )

        if args.global_model and len(pooled_frames) > 1:
            pooled = pd.concat(pooled_frames, ignore_index=True)
            train_and_save_model(
                dataset=pooled,
                artifact_name="global_lgbm_5m",
                feature_config=feat_cfg,
                train_config=train_cfg,
            )


if __name__ == "__main__":
    main()