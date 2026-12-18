"""Data loading, coordinate lookup, market index utilities, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML pipeline configuration from disk."""
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_datasets(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load training, validation, template, and December input CSVs with parsed dates."""
    paths = config["paths"]
    train_df = pd.read_csv(paths["train_data"])
    val_df = pd.read_csv(paths["validation_data"])
    template_df = pd.read_csv(paths["validation_template"])
    dec_df = pd.read_csv(paths["december_inputs"])

    train_df["date"] = pd.to_datetime(train_df["date"])
    val_df["date"] = pd.to_datetime(val_df["date"])
    dec_df["date"] = pd.to_datetime(dec_df["date"])
    return train_df, val_df, template_df, dec_df


def add_rate_per_mile(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with rate_per_mile = posted_rate / distance."""
    out = df.copy()
    dist = np.clip(out["distance"].to_numpy(dtype=float), 1e-6, None)
    out["rate_per_mile"] = out["posted_rate"].to_numpy(dtype=float) / dist
    return out


def filter_clean_rpm(
    df: pd.DataFrame,
    rpm_min: float = 1.2,
    rpm_max: float = 4.0,
) -> pd.DataFrame:
    """Filter training rows to clean rate_per_mile bounds without altering index assumptions."""
    dist = np.clip(df["distance"].to_numpy(dtype=float), 1e-6, None)
    rpm = df["posted_rate"].to_numpy(dtype=float) / dist
    mask = (rpm >= rpm_min) & (rpm <= rpm_max)
    return df.loc[mask].copy()


def build_city_coordinate_lookup(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Build deterministic city -> (lat, lon) coordinate dictionary from observed pickup/delivery rows."""
    pickup_coords = df[["pickup", "pickup_lat", "pickup_lon"]].rename(
        columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
    )
    delivery_coords = df[["delivery", "delivery_lat", "delivery_lon"]].rename(
        columns={"delivery": "city", "delivery_lat": "lat", "delivery_lon": "lon"}
    )
    combined = pd.concat([pickup_coords, delivery_coords], ignore_index=True)
    grouped = combined.groupby("city")[["lat", "lon"]].median()
    return {
        city: (float(row["lat"]), float(row["lon"]))
        for city, row in grouped.iterrows()
    }


def aggregate_daily_market_index(
    df: pd.DataFrame,
    fallback_value: float | None = None,
) -> pd.Series:
    """Aggregate per-load market_index by date using daily median to suppress ~0.025 per-load jitter."""
    dates = pd.to_datetime(df["date"])
    if "market_index" not in df.columns:
        fb = 1.0 if fallback_value is None else float(fallback_value)
        return pd.Series(fb, index=df.index, dtype=float)

    daily_medians = df.groupby(dates)["market_index"].median()
    if fallback_value is None:
        observed = df["market_index"].dropna()
        fallback_value = float(observed.median()) if len(observed) > 0 else 1.0
    mapped = dates.map(daily_medians).fillna(float(fallback_value)).astype(float)
    return mapped


def forecast_calendar_market_index(
    train_df: pd.DataFrame,
    target_dates: pd.Series | pd.DatetimeIndex,
) -> pd.Series:
    """Fit a seasonal + day-of-week Ridge model on Jan-Oct daily market_index for sensitivity checks."""
    tr_dates = pd.to_datetime(train_df["date"])
    daily = (
        train_df.groupby(tr_dates)["market_index"]
        .median()
        .dropna()
        .rename("mi")
        .reset_index()
    )
    daily.columns = ["date", "mi"]

    def _calendar_design(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
        dt = pd.to_datetime(dates)
        doy = dt.dayofyear.to_numpy(dtype=float) if hasattr(dt, "dayofyear") else dt.dt.dayofyear.to_numpy(dtype=float)
        dow = dt.dayofweek.to_numpy(dtype=float) if hasattr(dt, "dayofweek") else dt.dt.dayofweek.to_numpy(dtype=float)
        cols = [
            np.sin(2.0 * np.pi * doy / 365.0),
            np.cos(2.0 * np.pi * doy / 365.0),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(4.0 * np.pi * dow / 7.0),
            np.cos(4.0 * np.pi * dow / 7.0),
        ]
        return np.column_stack(cols)

    model = Ridge(alpha=2.0, random_state=42)
    model.fit(_calendar_design(daily["date"]), daily["mi"].to_numpy())
    preds = model.predict(_calendar_design(target_dates))
    return pd.Series(np.clip(preds, 0.5, 1.8), index=getattr(target_dates, "index", None), dtype=float)


def prepare_december_inputs(
    dec_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach training coordinates and Dec daily market_index (plus calendar sensitivity copy)."""
    coord_lookup = build_city_coordinate_lookup(train_df)
    base = dec_df.copy()
    base["date"] = pd.to_datetime(base["date"])

    missing_cities = set(base["pickup"]).union(set(base["delivery"])) - set(coord_lookup)
    if missing_cities:
        raise ValueError(f"Missing coordinates in training lookup for cities: {sorted(missing_cities)}")

    base["pickup_lat"] = base["pickup"].map(lambda c: coord_lookup[c][0])
    base["pickup_lon"] = base["pickup"].map(lambda c: coord_lookup[c][1])
    base["delivery_lat"] = base["delivery"].map(lambda c: coord_lookup[c][0])
    base["delivery_lon"] = base["delivery"].map(lambda c: coord_lookup[c][1])

    val_dates = pd.to_datetime(val_df["date"])
    val_daily_mi = val_df.groupby(val_dates)["market_index"].median()
    mi_obs = train_df["market_index"].dropna()
    fallback_mi = float(mi_obs.median()) if len(mi_obs) > 0 else 1.0

    primary_df = base.copy()
    primary_df["market_index"] = primary_df["date"].map(val_daily_mi).fillna(fallback_mi).astype(float)

    sensitivity_df = base.copy()
    sensitivity_df["market_index"] = forecast_calendar_market_index(train_df, sensitivity_df["date"]).to_numpy()
    return primary_df, sensitivity_df


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and MdAPE (%) for positive dollar predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    errors = y_true_arr - y_pred_arr
    abs_errors = np.abs(errors)
    ape = abs_errors / np.clip(np.abs(y_true_arr), 1e-9, None) * 100.0

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}mae": float(np.mean(abs_errors)),
        f"{p}rmse": float(np.sqrt(np.mean(errors ** 2))),
        f"{p}mape": float(np.mean(ape)),
        f"{p}mdape": float(np.median(ape)),
    }


def evaluate_predictions(
    df: pd.DataFrame,
    y_pred_rate: np.ndarray,
    rpm_min: float = 1.2,
    rpm_max: float = 4.0,
) -> dict[str, float]:
    """Compute both full-fold metrics and clean-slice (1.2 <= rpm <= 4.0) metrics."""
    y_true = df["posted_rate"].to_numpy(dtype=float)
    y_pred = np.asarray(y_pred_rate, dtype=float)
    dist = np.clip(df["distance"].to_numpy(dtype=float), 1e-6, None)
    rpm = y_true / dist
    clean_mask = (rpm >= rpm_min) & (rpm <= rpm_max)

    metrics = {
        "n_total": int(len(df)),
        "n_clean": int(clean_mask.sum()),
    }
    full_m = compute_regression_metrics(y_true, y_pred, prefix="full")
    metrics["full_mae"] = full_m["full_mae"]
    metrics["full_mdape"] = full_m["full_mdape"]
    metrics["full_rmse"] = full_m["full_rmse"]

    clean_m = compute_regression_metrics(y_true[clean_mask], y_pred[clean_mask], prefix="clean")
    metrics["clean_mae"] = clean_m["clean_mae"]
    metrics["clean_rmse"] = clean_m["clean_rmse"]
    metrics["clean_mape"] = clean_m["clean_mape"]
    metrics["clean_mdape"] = clean_m["clean_mdape"]
    return metrics
