"""Model factory and custom HybridTrendLGBM estimator for freight rate prediction."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FreightFeatureBuilder, WeightCleaner


LINEAR_BASE_COLUMNS = [
    "eq_Flatbed",
    "eq_Reefer",
    "log_dist",
    "inv_dist",
    "weight_k",
    "weight_sq",
    "weight_is_missing",
    "day_num",
    "qe_exp_smooth",
    "daily_market_index",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "circuity_ratio",
    "bearing_sin",
    "bearing_cos",
]


def build_linear_basis(X: pd.DataFrame) -> pd.DataFrame:
    """Build a linearly independent, well-conditioned basis for HuberRegressor.

    Avoids exact collinearity (such as midpoint/delta coordinates alongside raw lat/lon)
    so L-BFGS converges in under one second while preserving quadratic spatial curvature,
    smooth continuous quarter-end exponential ramps (no hard 14-day cutoff), and
    equipment interactions.
    """
    basis = X[LINEAR_BASE_COLUMNS].copy()
    basis["p_lat2"] = (basis["pickup_lat"] - 37.0) ** 2
    basis["p_lon2"] = (basis["pickup_lon"] + 90.0) ** 2
    basis["d_lat2"] = (basis["delivery_lat"] - 37.0) ** 2
    basis["d_lon2"] = (basis["delivery_lon"] + 90.0) ** 2
    basis["mi_x_reefer"] = basis["daily_market_index"] * basis["eq_Reefer"]
    basis["mi_x_flatbed"] = basis["daily_market_index"] * basis["eq_Flatbed"]
    basis["logdist_x_reefer"] = basis["log_dist"] * basis["eq_Reefer"]
    basis["logdist_x_flatbed"] = basis["log_dist"] * basis["eq_Flatbed"]
    basis["qe_x_flatbed"] = basis["qe_exp_smooth"] * basis["eq_Flatbed"]
    basis["qe_x_reefer"] = basis["qe_exp_smooth"] * basis["eq_Reefer"]
    return basis


class HuberLinearModel(BaseEstimator, RegressorMixin):
    """Scaled HuberRegressor baseline with nonlinear distance, spatial, and quarter-end terms."""

    def __init__(
        self,
        target_mode: str = "log_rpm",
        max_iter: int = 500,
        alpha: float = 1.0,
        epsilon: float = 1.35,
    ) -> None:
        self.target_mode = target_mode
        self.max_iter = max_iter
        self.alpha = alpha
        self.epsilon = epsilon

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "HuberLinearModel":
        """Fit scaled HuberRegressor on rate_per_mile or log(rate_per_mile)."""
        y_arr = np.asarray(y, dtype=float)
        y_target = np.log(np.clip(y_arr, 1e-6, None)) if self.target_mode == "log_rpm" else y_arr
        X_lin = build_linear_basis(X)
        self.linear_feature_names_ = list(X_lin.columns)
        self.model_ = make_pipeline(
            StandardScaler(),
            HuberRegressor(max_iter=self.max_iter, alpha=self.alpha, epsilon=self.epsilon),
        )
        self.model_.fit(X_lin, y_target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive rate_per_mile values."""
        X_lin = build_linear_basis(X)[self.linear_feature_names_]
        raw = self.model_.predict(X_lin)
        if self.target_mode == "log_rpm":
            return np.exp(raw)
        return np.clip(raw, 0.1, None)


class HybridTrendLGBM(BaseEstimator, RegressorMixin):
    """Two-stage hybrid estimator combining extrapolatable linear drift with residual LightGBM.

    Stage 1 fits a scaled HuberRegressor on linear time trend, quarter-end ramp,
    daily market_index, base distance curve, and quadratic coordinates so future-month
    drift extrapolates smoothly past the October training boundary.

    Stage 2 fits LightGBM on stationary residuals excluding unbounded day_num so
    gradient-boosted trees capture nonlinear regional clusters, equipment interactions,
    weight curves, and day-of-week patterns without flat-lining in Nov-Dec.
    """

    def __init__(
        self,
        target_mode: str = "log_rpm",
        huber_max_iter: int = 500,
        huber_alpha: float = 1.0,
        huber_epsilon: float = 1.35,
        lgbm_objective: str = "huber",
        lgbm_alpha: float = 1.0,
        n_estimators: int = 450,
        learning_rate: float = 0.04,
        num_leaves: int = 45,
        min_child_samples: int = 25,
        subsample: float = 0.85,
        colsample_bytree: float = 0.85,
        n_jobs: int = 4,
        random_state: int = 42,
    ) -> None:
        self.target_mode = target_mode
        self.huber_max_iter = huber_max_iter
        self.huber_alpha = huber_alpha
        self.huber_epsilon = huber_epsilon
        self.lgbm_objective = lgbm_objective
        self.lgbm_alpha = lgbm_alpha
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> "HybridTrendLGBM":
        """Fit Stage 1 HuberRegressor followed by Stage 2 LightGBM on Stage 1 residuals."""
        y_arr = np.asarray(y, dtype=float)
        y_target = np.log(np.clip(y_arr, 1e-6, None)) if self.target_mode == "log_rpm" else y_arr

        X_lin = build_linear_basis(X)
        self.stage1_feature_names_ = list(X_lin.columns)
        self.stage1_model_ = make_pipeline(
            StandardScaler(),
            HuberRegressor(
                max_iter=self.huber_max_iter,
                alpha=self.huber_alpha,
                epsilon=self.huber_epsilon,
            ),
        )
        self.stage1_model_.fit(X_lin, y_target)

        stage1_pred = self.stage1_model_.predict(X_lin)
        residuals = y_target - stage1_pred

        self.stage2_feature_names_ = [col for col in X.columns if col != "day_num"]
        self.stage2_model_ = lgb.LGBMRegressor(
            objective=self.lgbm_objective,
            alpha=self.lgbm_alpha,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            verbose=-1,
        )
        self.stage2_model_.fit(X[self.stage2_feature_names_], residuals)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive rate_per_mile by combining Stage 1 and Stage 2 outputs."""
        X_lin = build_linear_basis(X)[self.stage1_feature_names_]
        s1_pred = self.stage1_model_.predict(X_lin)
        s2_pred = self.stage2_model_.predict(X[self.stage2_feature_names_])
        combined = s1_pred + s2_pred
        if self.target_mode == "log_rpm":
            return np.exp(combined)
        return np.clip(combined, 0.1, None)


MODEL_DISPLAY_NAMES = {
    "huber_linear": "HuberLinearModel",
    "hist_gb": "HistGradientBoosting",
    "lightgbm": "LightGBM",
    "hybrid_trend_lgbm": "HybridTrendLGBM",
}


def create_regressor(model_key: str, config: dict[str, Any]) -> BaseEstimator:
    """Instantiate one of the four configured regression estimators with deterministic seed."""
    seed = int(config.get("seed", 42))
    params = dict(config["models"][model_key])

    if model_key == "huber_linear":
        return HuberLinearModel(**params)
    if model_key == "hist_gb":
        return HistGradientBoostingRegressor(random_state=seed, **params)
    if model_key == "lightgbm":
        return lgb.LGBMRegressor(subsample_freq=1, random_state=seed, verbose=-1, **params)
    if model_key == "hybrid_trend_lgbm":
        return HybridTrendLGBM(random_state=seed, **params)
    raise ValueError(f"Unknown model key: {model_key}")


def build_model_pipeline(
    model_key: str,
    config: dict[str, Any],
    include_city_te: bool = False,
) -> Pipeline:
    """Create a complete end-to-end scikit-learn Pipeline from raw load rows to rate_per_mile."""
    cleaning = config["cleaning"]
    te_smooth = float(config["cv"]["stress_test"].get("city_te_smoothing", 30.0))
    return Pipeline(
        steps=[
            ("weight_cleaner", WeightCleaner()),
            (
                "feature_builder",
                FreightFeatureBuilder(
                    reference_date=cleaning["reference_date"],
                    quarter_ends=cleaning["quarter_ends"],
                    qe_tau_days=float(cleaning["qe_tau_days"]),
                    qe_ramp_window_days=int(cleaning["qe_ramp_window_days"]),
                    min_haversine_miles=float(cleaning["min_haversine_miles"]),
                    circuity_clip_quantile=float(cleaning.get("circuity_clip_quantile", 0.995)),
                    include_city_te=include_city_te,
                    city_te_smoothing=te_smooth,
                ),
            ),
            ("regressor", create_regressor(model_key, config)),
        ]
    )


def predict_posted_rates(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predict strictly positive posted_rate ($) = max(pred_rpm, 0.1) * distance."""
    pred_rpm = np.clip(pipeline.predict(df), 0.1, None)
    return pred_rpm * df["distance"].to_numpy(dtype=float)
