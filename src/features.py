"""Custom scikit-learn preprocessing and freight domain feature engineering transformers."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data_utils import aggregate_daily_market_index


def haversine_miles(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute great-circle distance in miles between pickup and delivery coordinates."""
    earth_radius_miles = 3958.8
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing_sin_cos(
    lat1: np.ndarray | pd.Series,
    lon1: np.ndarray | pd.Series,
    lat2: np.ndarray | pd.Series,
    lon2: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous sin/cos components of the initial route bearing."""
    r_lat1, r_lon1, r_lat2, r_lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlon = r_lon2 - r_lon1
    y = np.sin(dlon) * np.cos(r_lat2)
    x = np.cos(r_lat1) * np.sin(r_lat2) - np.sin(r_lat1) * np.cos(r_lat2) * np.cos(dlon)
    theta = np.arctan2(y, x)
    return np.sin(theta), np.cos(theta)


class WeightCleaner(BaseEstimator, TransformerMixin):
    """Fix sign-flipped negative weights via abs() and impute missing weights by equipment median.

    All imputation medians are fit strictly on training rows to prevent data leakage.
    """

    def __init__(self, weight_col: str = "weight", equipment_col: str = "equipment") -> None:
        self.weight_col = weight_col
        self.equipment_col = equipment_col

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "WeightCleaner":
        """Learn equipment-level and global weight medians from absolute training weights."""
        weights_abs = pd.to_numeric(X[self.weight_col], errors="coerce").abs()
        temp = pd.DataFrame({"equip": X[self.equipment_col], "w": weights_abs})
        medians = temp.groupby("equip")["w"].median().dropna()
        self.equipment_medians_: dict[str, float] = {str(k): float(v) for k, v in medians.items()}
        global_med = weights_abs.median()
        self.global_median_: float = float(global_med) if pd.notna(global_med) else 31500.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return DataFrame with cleaned weight and missing/sign-flip indicators."""
        out = X.copy()
        raw_weight = pd.to_numeric(out[self.weight_col], errors="coerce")
        out["weight_was_negative"] = (raw_weight < 0).astype(float)
        out["weight_is_missing"] = raw_weight.isna().astype(float)

        cleaned = raw_weight.abs()
        equip_fill = out[self.equipment_col].astype(str).map(self.equipment_medians_)
        cleaned = cleaned.fillna(equip_fill).fillna(self.global_median_)
        out[self.weight_col] = cleaned.astype(float)
        return out


class FreightFeatureBuilder(BaseEstimator, TransformerMixin):
    """Build leakage-free freight pricing features while explicitly dropping quote_signal.

    Why quote_signal is dropped:
        Monthly exploratory diagnostics show quote_signal flips correlation sign with
        rate_per_mile across regimes (~+0.99 in Jan/Feb/Mar/Jun/Sep, ~-0.99 in Apr/May/Jul/Oct,
        and zero-correlation noise in Aug and Nov-Dec validation). Keeping it causes catastrophic
        out-of-time failures.

    Why daily market_index is aggregated within each split:
        Per-load market_index includes ~0.025 iid observation noise; aggregating to the daily
        median within each passed split recovers the true daily market signal without cross-split
        leakage.
    """

    def __init__(
        self,
        reference_date: str = "2025-01-01",
        quarter_ends: Iterable[str] = ("2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"),
        qe_tau_days: float = 10.0,
        qe_ramp_window_days: int = 14,
        min_haversine_miles: float = 5.0,
        circuity_clip_quantile: float = 0.995,
        include_city_te: bool = False,
        city_te_smoothing: float = 30.0,
    ) -> None:
        self.reference_date = reference_date
        self.quarter_ends = tuple(quarter_ends)
        self.qe_tau_days = qe_tau_days
        self.qe_ramp_window_days = qe_ramp_window_days
        self.min_haversine_miles = min_haversine_miles
        self.circuity_clip_quantile = circuity_clip_quantile
        self.include_city_te = include_city_te
        self.city_te_smoothing = city_te_smoothing

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> "FreightFeatureBuilder":
        """Fit fallback market_index median, circuity upper cap, and optional city target encodings."""
        if "market_index" in X.columns:
            mi_obs = pd.to_numeric(X["market_index"], errors="coerce").dropna()
            self.fallback_market_index_ = float(mi_obs.median()) if len(mi_obs) > 0 else 1.0
        else:
            self.fallback_market_index_ = 1.0

        dist = pd.to_numeric(X["distance"], errors="coerce").to_numpy(dtype=float)
        hav = haversine_miles(
            X["pickup_lat"].to_numpy(dtype=float),
            X["pickup_lon"].to_numpy(dtype=float),
            X["delivery_lat"].to_numpy(dtype=float),
            X["delivery_lon"].to_numpy(dtype=float),
        )
        raw_circuity = dist / np.clip(hav, self.min_haversine_miles, None)
        self.circuity_upper_cap_: float = float(np.nanquantile(raw_circuity, self.circuity_clip_quantile))

        self.ref_ts_ = pd.Timestamp(self.reference_date)
        self.qe_dates_ = pd.to_datetime(list(self.quarter_ends)).to_numpy(dtype="datetime64[D]")

        self.pickup_te_map_: dict[str, float] = {}
        self.delivery_te_map_: dict[str, float] = {}
        self.global_target_mean_: float = 0.0

        if self.include_city_te and y is not None and "pickup" in X.columns and "delivery" in X.columns:
            y_arr = np.asarray(y, dtype=float)
            self.global_target_mean_ = float(np.mean(y_arr))
            centered = y_arr - self.global_target_mean_
            tmp = pd.DataFrame(
                {
                    "pickup": X["pickup"].astype(str).to_numpy(),
                    "delivery": X["delivery"].astype(str).to_numpy(),
                    "centered": centered,
                }
            )
            p_stats = tmp.groupby("pickup")["centered"].agg(["count", "mean"])
            d_stats = tmp.groupby("delivery")["centered"].agg(["count", "mean"])
            s = float(self.city_te_smoothing)
            self.pickup_te_map_ = {
                str(k): float((row["count"] * row["mean"]) / (row["count"] + s))
                for k, row in p_stats.iterrows()
            }
            self.delivery_te_map_ = {
                str(k): float((row["count"] * row["mean"]) / (row["count"] + s))
                for k, row in d_stats.iterrows()
            }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw load dataframe into continuous, spatial, temporal, and market features."""
        df = X.copy()
        # Explicitly drop quote_signal if present so no downstream model can ever consume it.
        if "quote_signal" in df.columns:
            df = df.drop(columns=["quote_signal"])

        dates = pd.to_datetime(df["date"])
        out = pd.DataFrame(index=df.index)

        # Weight features (already cleaned by WeightCleaner)
        w = pd.to_numeric(df["weight"], errors="coerce").abs().fillna(31500.0)
        out["weight_k"] = w.to_numpy(dtype=float) / 1000.0
        out["weight_sq"] = (out["weight_k"] / 30.0) ** 2
        out["weight_is_missing"] = (
            df["weight_is_missing"].to_numpy(dtype=float)
            if "weight_is_missing" in df.columns
            else 0.0
        )

        # Distance basis
        dist = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float)
        out["distance"] = dist
        out["log_dist"] = np.log(np.clip(dist, 1.0, None))
        out["inv_dist"] = 100.0 / np.clip(dist, 1.0, None)

        # Continuous spatial geometry (generalizes cleanly to unseen cities)
        p_lat = df["pickup_lat"].to_numpy(dtype=float)
        p_lon = df["pickup_lon"].to_numpy(dtype=float)
        d_lat = df["delivery_lat"].to_numpy(dtype=float)
        d_lon = df["delivery_lon"].to_numpy(dtype=float)

        hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
        raw_circuity = dist / np.clip(hav, self.min_haversine_miles, None)
        circuity = np.clip(raw_circuity, None, self.circuity_upper_cap_)
        bsin, bcos = bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)

        out["haversine_miles"] = hav
        out["circuity_ratio"] = circuity
        out["bearing_sin"] = bsin
        out["bearing_cos"] = bcos
        out["pickup_lat"] = p_lat
        out["pickup_lon"] = p_lon
        out["delivery_lat"] = d_lat
        out["delivery_lon"] = d_lon
        out["mid_lat"] = 0.5 * (p_lat + d_lat)
        out["mid_lon"] = 0.5 * (p_lon + d_lon)
        out["delta_lat"] = d_lat - p_lat
        out["delta_lon"] = d_lon - p_lon
        out["abs_delta_lat"] = np.abs(out["delta_lat"])
        out["abs_delta_lon"] = np.abs(out["delta_lon"])

        # Equipment indicators (Dry Van as reference category)
        equip = df["equipment"].astype(str)
        out["eq_Flatbed"] = (equip == "Flatbed").astype(float).to_numpy()
        out["eq_Reefer"] = (equip == "Reefer").astype(float).to_numpy()

        # Secular time trend + day-of-week cycle
        out["day_num"] = (dates - self.ref_ts_).dt.days.to_numpy(dtype=float) / 365.0
        dow = dates.dt.dayofweek.to_numpy(dtype=float)
        out["dow"] = dow
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # Quarter-end surge features (Q1 Mar, Q2 Jun, Q3 Sep, Q4 Dec)
        d_arr = dates.to_numpy(dtype="datetime64[D]")
        diffs = (self.qe_dates_[:, None] - d_arr[None, :]).astype(int)
        days_to_qe = np.where(diffs >= 0, diffs, 9999).min(axis=0).astype(float)

        out["days_to_qe_clip"] = np.clip(days_to_qe, 0.0, 30.0)
        out["qe_ramp_14"] = np.clip(1.0 - days_to_qe / float(self.qe_ramp_window_days), 0.0, 1.0)
        out["qe_exp_smooth"] = np.exp(-days_to_qe / float(self.qe_tau_days))
        out["qe_exp_4"] = np.exp(-days_to_qe / 4.0)
        out["qe_is_14"] = (days_to_qe <= float(self.qe_ramp_window_days)).astype(float)

        # Daily median market_index aggregated strictly within split
        daily_mi = aggregate_daily_market_index(df, fallback_value=self.fallback_market_index_)
        out["daily_market_index"] = daily_mi.to_numpy(dtype=float)

        if self.include_city_te and "pickup" in df.columns and "delivery" in df.columns:
            out["pickup_city_te"] = (
                df["pickup"].astype(str).map(self.pickup_te_map_).fillna(0.0).to_numpy(dtype=float)
            )
            out["delivery_city_te"] = (
                df["delivery"].astype(str).map(self.delivery_te_map_).fillna(0.0).to_numpy(dtype=float)
            )

        return out
