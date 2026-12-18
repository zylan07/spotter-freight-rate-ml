"""Expanding time-series CV, unseen-city stress testing, and error slice diagnostics."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.data_utils import compute_regression_metrics, evaluate_predictions, filter_clean_rpm
from src.features import FreightFeatureBuilder, WeightCleaner
from src.models import MODEL_DISPLAY_NAMES, build_model_pipeline, create_regressor, predict_posted_rates


def _compute_oof_city_te(
    train_df: pd.DataFrame,
    y_rpm: np.ndarray,
    val_df: pd.DataFrame,
    smoothing: float = 30.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free 5-fold out-of-fold smoothed pickup/delivery target encodings."""
    log_y = np.log(np.clip(y_rpm, 1e-6, None))
    tr_pickup_te = np.zeros(len(train_df), dtype=float)
    tr_delivery_te = np.zeros(len(train_df), dtype=float)

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    p_series = train_df["pickup"].astype(str).reset_index(drop=True)
    d_series = train_df["delivery"].astype(str).reset_index(drop=True)

    for fit_idx, oof_idx in kf.split(train_df):
        g_mean = float(np.mean(log_y[fit_idx]))
        centered = log_y[fit_idx] - g_mean
        tmp = pd.DataFrame(
            {
                "pickup": p_series.iloc[fit_idx].to_numpy(),
                "delivery": d_series.iloc[fit_idx].to_numpy(),
                "c": centered,
            }
        )
        p_stats = tmp.groupby("pickup")["c"].agg(["count", "mean"])
        d_stats = tmp.groupby("delivery")["c"].agg(["count", "mean"])
        p_map = ((p_stats["count"] * p_stats["mean"]) / (p_stats["count"] + smoothing)).to_dict()
        d_map = ((d_stats["count"] * d_stats["mean"]) / (d_stats["count"] + smoothing)).to_dict()
        tr_pickup_te[oof_idx] = p_series.iloc[oof_idx].map(p_map).fillna(0.0).to_numpy()
        tr_delivery_te[oof_idx] = d_series.iloc[oof_idx].map(d_map).fillna(0.0).to_numpy()

    full_mean = float(np.mean(log_y))
    full_tmp = pd.DataFrame(
        {
            "pickup": p_series.to_numpy(),
            "delivery": d_series.to_numpy(),
            "c": log_y - full_mean,
        }
    )
    p_stats_all = full_tmp.groupby("pickup")["c"].agg(["count", "mean"])
    d_stats_all = full_tmp.groupby("delivery")["c"].agg(["count", "mean"])
    p_map_all = ((p_stats_all["count"] * p_stats_all["mean"]) / (p_stats_all["count"] + smoothing)).to_dict()
    d_map_all = ((d_stats_all["count"] * d_stats_all["mean"]) / (d_stats_all["count"] + smoothing)).to_dict()

    va_pickup_te = val_df["pickup"].astype(str).map(p_map_all).fillna(0.0).to_numpy(dtype=float)
    va_delivery_te = val_df["delivery"].astype(str).map(d_map_all).fillna(0.0).to_numpy(dtype=float)
    return tr_pickup_te, tr_delivery_te, va_pickup_te, va_delivery_te


def run_expanding_cv(
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Run expanding time-series validation across configured 2025 folds."""
    cleaning = config["cleaning"]
    rpm_min = float(cleaning["rpm_min"])
    rpm_max = float(cleaning["rpm_max"])

    rows: list[dict[str, Any]] = []
    fold_predictions: dict[str, dict[str, np.ndarray]] = {}

    for fold in config["cv"]["folds"]:
        fold_name = fold["name"]
        train_raw = train_df.loc[train_df["date"] < pd.Timestamp(fold["train_end"])].copy()
        val_raw = train_df.loc[
            (train_df["date"] >= pd.Timestamp(fold["val_start"]))
            & (train_df["date"] < pd.Timestamp(fold["val_end"]))
        ].copy()

        # Filter extreme target outliers ONLY on training rows; never drop validation rows.
        train_clean = filter_clean_rpm(train_raw, rpm_min=rpm_min, rpm_max=rpm_max)
        y_train_rpm = (train_clean["posted_rate"] / train_clean["distance"]).to_numpy(dtype=float)

        fold_predictions[fold_name] = {}
        for model_key, display_name in MODEL_DISPLAY_NAMES.items():
            pipe = build_model_pipeline(model_key, config)
            t0 = time.perf_counter()
            pipe.fit(train_clean, y_train_rpm)
            fit_seconds = time.perf_counter() - t0

            preds_rate = predict_posted_rates(pipe, val_raw)
            fold_predictions[fold_name][model_key] = preds_rate
            metrics = evaluate_predictions(val_raw, preds_rate, rpm_min=rpm_min, rpm_max=rpm_max)
            rows.append(
                {
                    "fold": fold_name,
                    "model_key": model_key,
                    "model": display_name,
                    "train_rows_raw": int(len(train_raw)),
                    "train_rows_clean": int(len(train_clean)),
                    "fit_seconds": round(fit_seconds, 2),
                    **metrics,
                }
            )

    return pd.DataFrame(rows), fold_predictions


def run_unseen_city_stress_test(
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Evaluate all models + spatial-vs-city ablation when 8 cities are held out from training."""
    cleaning = config["cleaning"]
    rpm_min = float(cleaning["rpm_min"])
    rpm_max = float(cleaning["rpm_max"])
    st_cfg = config["cv"]["stress_test"]
    held_out = set(st_cfg["held_out_cities"])

    train_raw = train_df.loc[
        (train_df["date"] < pd.Timestamp(st_cfg["train_end"]))
        & (~train_df["pickup"].isin(held_out))
        & (~train_df["delivery"].isin(held_out))
    ].copy()
    val_raw = train_df.loc[
        (train_df["date"] >= pd.Timestamp(st_cfg["val_start"]))
        & (train_df["date"] < pd.Timestamp(st_cfg["val_end"]))
    ].copy()

    train_clean = filter_clean_rpm(train_raw, rpm_min=rpm_min, rpm_max=rpm_max)
    y_train_rpm = (train_clean["posted_rate"] / train_clean["distance"]).to_numpy(dtype=float)

    unseen_mask = (val_raw["pickup"].isin(held_out) | val_raw["delivery"].isin(held_out)).to_numpy()
    val_rpm = (val_raw["posted_rate"] / val_raw["distance"]).to_numpy(dtype=float)
    clean_mask = (val_rpm >= rpm_min) & (val_rpm <= rpm_max)

    rows: list[dict[str, Any]] = []
    stress_preds: dict[str, np.ndarray] = {}

    def _record_row(variant_key: str, variant_label: str, preds: np.ndarray, fit_sec: float) -> None:
        overall = evaluate_predictions(val_raw, preds, rpm_min=rpm_min, rpm_max=rpm_max)
        um_clean = unseen_mask & clean_mask
        sm_clean = (~unseen_mask) & clean_mask
        y_true = val_raw["posted_rate"].to_numpy(dtype=float)
        unseen_m = compute_regression_metrics(y_true[um_clean], preds[um_clean], prefix="unseen_clean")
        seen_m = compute_regression_metrics(y_true[sm_clean], preds[sm_clean], prefix="seen_clean")
        rows.append(
            {
                "variant_key": variant_key,
                "model": variant_label,
                "train_rows_clean": int(len(train_clean)),
                "val_unseen_rows": int(unseen_mask.sum()),
                "fit_seconds": round(fit_sec, 2),
                **overall,
                "unseen_clean_mae": unseen_m["unseen_clean_mae"],
                "unseen_clean_mape": unseen_m["unseen_clean_mape"],
                "seen_clean_mae": seen_m["seen_clean_mae"],
                "seen_clean_mape": seen_m["seen_clean_mape"],
            }
        )

    for model_key, display_name in MODEL_DISPLAY_NAMES.items():
        pipe = build_model_pipeline(model_key, config, include_city_te=False)
        t0 = time.perf_counter()
        pipe.fit(train_clean, y_train_rpm)
        fit_sec = time.perf_counter() - t0
        preds = predict_posted_rates(pipe, val_raw)
        stress_preds[model_key] = preds
        _record_row(model_key, f"{display_name} (Spatial Only)", preds, fit_sec)

    # Explicit ablation: HybridTrendLGBM with OOF regularized city target encoding
    t0 = time.perf_counter()
    wc = WeightCleaner()
    fb = FreightFeatureBuilder(
        reference_date=cleaning["reference_date"],
        quarter_ends=cleaning["quarter_ends"],
        qe_tau_days=float(cleaning["qe_tau_days"]),
        qe_ramp_window_days=int(cleaning["qe_ramp_window_days"]),
        min_haversine_miles=float(cleaning["min_haversine_miles"]),
        circuity_clip_quantile=float(cleaning.get("circuity_clip_quantile", 0.995)),
    )
    X_tr = fb.fit_transform(wc.fit_transform(train_clean))
    X_va = fb.transform(wc.transform(val_raw))
    tr_p_te, tr_d_te, va_p_te, va_d_te = _compute_oof_city_te(
        train_clean,
        y_train_rpm,
        val_raw,
        smoothing=float(st_cfg.get("city_te_smoothing", 30.0)),
        seed=int(config.get("seed", 42)),
    )
    X_tr["pickup_city_te"] = tr_p_te
    X_tr["delivery_city_te"] = tr_d_te
    X_va["pickup_city_te"] = va_p_te
    X_va["delivery_city_te"] = va_d_te

    reg_te = create_regressor("hybrid_trend_lgbm", config)
    reg_te.fit(X_tr, y_train_rpm)
    fit_sec_te = time.perf_counter() - t0
    preds_te = np.clip(reg_te.predict(X_va), 0.1, None) * val_raw["distance"].to_numpy(dtype=float)
    stress_preds["hybrid_plus_city_te"] = preds_te
    _record_row("hybrid_plus_city_te", "HybridTrendLGBM (+OOF City TE)", preds_te, fit_sec_te)

    return pd.DataFrame(rows), stress_preds


def compute_slice_metrics(
    train_df: pd.DataFrame,
    fold2_preds: dict[str, np.ndarray],
    stress_preds: dict[str, np.ndarray],
    selected_model_key: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute error slices on Fold 2 (Sep-Oct) and Stress Test for haul length, equipment, quarter-end, and unseen cities."""
    cleaning = config["cleaning"]
    rpm_min = float(cleaning["rpm_min"])
    rpm_max = float(cleaning["rpm_max"])

    fold2_cfg = config["cv"]["folds"][-1]
    val_f2 = train_df.loc[
        (train_df["date"] >= pd.Timestamp(fold2_cfg["val_start"]))
        & (train_df["date"] < pd.Timestamp(fold2_cfg["val_end"]))
    ].copy()
    preds_f2 = fold2_preds[selected_model_key]

    rpm_f2 = (val_f2["posted_rate"] / val_f2["distance"]).to_numpy(dtype=float)
    clean_f2 = (rpm_f2 >= rpm_min) & (rpm_f2 <= rpm_max)

    qe_dates = pd.to_datetime(cleaning["quarter_ends"]).to_numpy(dtype="datetime64[D]")
    d_arr = val_f2["date"].to_numpy(dtype="datetime64[D]")
    diffs = (qe_dates[:, None] - d_arr[None, :]).astype(int)
    days_to_qe = np.where(diffs >= 0, diffs, 9999).min(axis=0)

    slices: list[tuple[str, str, pd.DataFrame, np.ndarray]] = []
    dist = val_f2["distance"]
    slices.append(("Haul Length", "Short (<400 mi)", val_f2[clean_f2 & (dist < 400)], preds_f2[clean_f2 & (dist < 400)]))
    slices.append(("Haul Length", "Medium (400-1000 mi)", val_f2[clean_f2 & (dist >= 400) & (dist <= 1000)], preds_f2[clean_f2 & (dist >= 400) & (dist <= 1000)]))
    slices.append(("Haul Length", "Long (>1000 mi)", val_f2[clean_f2 & (dist > 1000)], preds_f2[clean_f2 & (dist > 1000)]))

    for eq in ["Dry Van", "Flatbed", "Reefer"]:
        m = clean_f2 & (val_f2["equipment"] == eq).to_numpy()
        slices.append(("Equipment", eq, val_f2[m], preds_f2[m]))

    qe_mask = clean_f2 & (days_to_qe <= int(cleaning["qe_ramp_window_days"]))
    non_qe_mask = clean_f2 & (days_to_qe > int(cleaning["qe_ramp_window_days"]))
    slices.append(("Quarter-End Regime", "Q3 End Window (<=14d)", val_f2[qe_mask], preds_f2[qe_mask]))
    slices.append(("Quarter-End Regime", "Non-Quarter-End (>14d)", val_f2[non_qe_mask], preds_f2[non_qe_mask]))

    # Unseen vs Seen cities from stress test (Sep-Oct)
    st_cfg = config["cv"]["stress_test"]
    held_out = set(st_cfg["held_out_cities"])
    preds_st = stress_preds[selected_model_key]
    unseen_m = (val_f2["pickup"].isin(held_out) | val_f2["delivery"].isin(held_out)).to_numpy()
    slices.append(("City Novelty (Stress Test)", "Unseen Cities (8 held-out)", val_f2[clean_f2 & unseen_m], preds_st[clean_f2 & unseen_m]))
    slices.append(("City Novelty (Stress Test)", "Seen Cities Only", val_f2[clean_f2 & (~unseen_m)], preds_st[clean_f2 & (~unseen_m)]))

    records = []
    for group, label, sub_df, sub_pred in slices:
        m = compute_regression_metrics(sub_df["posted_rate"].to_numpy(dtype=float), sub_pred)
        records.append(
            {
                "slice_group": group,
                "slice_label": label,
                "n_clean": int(len(sub_df)),
                **m,
            }
        )
    return pd.DataFrame(records)


def select_best_model(cv_df: pd.DataFrame, stress_df: pd.DataFrame, config: dict[str, Any]) -> str:
    """Automatically select the winning model based on Sep-Oct Fold 2 clean MAE and unseen-city performance."""
    fold2_name = config["cv"]["folds"][-1]["name"]
    f2 = cv_df.loc[cv_df["fold"] == fold2_name].sort_values("clean_mae", ascending=True)
    best_key = str(f2.iloc[0]["model_key"])

    # Also verify stress test unseen-city clean MAE consistency
    st_spatial = stress_df.loc[stress_df["variant_key"].isin(MODEL_DISPLAY_NAMES.keys())].sort_values(
        "unseen_clean_mae", ascending=True
    )
    stress_best_key = str(st_spatial.iloc[0]["variant_key"])
    if best_key != stress_best_key:
        # Combine normalized ranks if ever split
        merged = f2[["model_key", "clean_mae"]].merge(
            st_spatial[["variant_key", "unseen_clean_mae"]],
            left_on="model_key",
            right_on="variant_key",
        )
        merged["combined"] = merged["clean_mae"] + merged["unseen_clean_mae"]
        best_key = str(merged.sort_values("combined").iloc[0]["model_key"])
    return best_key
