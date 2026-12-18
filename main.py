"""CLI entry point orchestrating CV, stress testing, model refit, prediction, scoring, and reporting."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_utils import filter_clean_rpm, load_config, load_datasets, prepare_december_inputs
from src.models import MODEL_DISPLAY_NAMES, build_model_pipeline, predict_posted_rates
from src.reporting import (
    build_docx_report,
    plot_december_curve_overlay,
    plot_model_comparison_and_slices,
    plot_quarter_end_surge,
    plot_quote_signal_regime,
)
from src.validation import (
    compute_slice_metrics,
    run_expanding_cv,
    run_unseen_city_stress_test,
    select_best_model,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the Spotter freight rate ML pipeline."""
    parser = argparse.ArgumentParser(description="Spotter Freight Rate Prediction Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--skip-report", action="store_true", help="Skip diagnostic chart and DOCX report generation")
    parser.add_argument("--skip-scorer", action="store_true", help="Skip running official score.py verification")
    return parser.parse_args()


def _verify_and_save_outputs(
    val_df: pd.DataFrame,
    val_preds: np.ndarray,
    template_df: pd.DataFrame,
    dec_raw_df: pd.DataFrame,
    dec_primary_preds: np.ndarray,
    config: dict[str, Any],
) -> None:
    """Align and persist validation_predictions.csv and data/december_chart_inputs.csv."""
    paths = config["paths"]

    if np.any(val_preds <= 0) or not np.all(np.isfinite(val_preds)):
        raise ValueError("Validation predictions contain non-positive or non-finite values.")
    if np.any(dec_primary_preds <= 0) or not np.all(np.isfinite(dec_primary_preds)):
        raise ValueError("December predictions contain non-positive or non-finite values.")

    val_pred_map = dict(zip(val_df["load_id"].astype(str), np.round(val_preds, 2)))
    out_val = template_df[["load_id"]].copy()
    out_val["predicted_rate"] = out_val["load_id"].astype(str).map(val_pred_map)
    if out_val["predicted_rate"].isna().any():
        raise ValueError("Missing validation predictions when aligning to template load_id values.")
    out_val.to_csv(paths["validation_predictions"], index=False)

    out_dec = dec_raw_df.copy()
    out_dec["date"] = pd.to_datetime(out_dec["date"]).dt.strftime("%Y-%m-%d")
    out_dec["predicted_rate"] = np.round(dec_primary_preds, 2)
    expected_dec_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    out_dec = out_dec[expected_dec_cols]
    out_dec.to_csv(paths["december_inputs"], index=False)


def main() -> None:
    """Execute end-to-end training, cross-validation, prediction, scoring, and reporting."""
    args = parse_args()
    t_start = time.perf_counter()

    config = load_config(args.config)
    np.random.seed(int(config.get("seed", 42)))

    paths = config["paths"]
    artifacts_dir = Path(paths["artifacts_dir"])
    figures_dir = Path(paths["figures_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_df, val_df, template_df, dec_raw_df = load_datasets(config)

    print("Running expanding time-series cross-validation...")
    cv_df, fold_preds = run_expanding_cv(train_df, config)
    cv_df.to_csv(paths["cv_results_csv"], index=False)
    print("\n=== Expanding Time CV Results ===")
    print(cv_df[["fold", "model", "full_mae", "full_mdape", "clean_mae", "clean_mape", "clean_rmse", "fit_seconds"]].to_string(index=False))

    print("\nRunning unseen-city spatio-temporal stress test (8 held-out cities)...")
    stress_df, stress_preds = run_unseen_city_stress_test(train_df, config)
    stress_df.to_csv(paths["stress_results_csv"], index=False)
    print("\n=== Unseen-City Stress Test Results ===")
    print(stress_df[["model", "clean_mae", "unseen_clean_mae", "unseen_clean_mape", "seen_clean_mae", "seen_clean_mape"]].to_string(index=False))

    selected_key = select_best_model(cv_df, stress_df, config)
    selected_display = MODEL_DISPLAY_NAMES[selected_key]
    print(f"\nSelected winning model: {selected_display} ({selected_key})")

    fold2_name = config["cv"]["folds"][-1]["name"]
    slice_df = compute_slice_metrics(
        train_df,
        fold_preds[fold2_name],
        stress_preds,
        selected_key,
        config,
    )
    slice_df.to_csv(paths["slice_results_csv"], index=False)
    print("\n=== Winning Model Error Slices ===")
    print(slice_df[["slice_group", "slice_label", "n_clean", "mae", "rmse", "mape", "mdape"]].to_string(index=False))

    # Refit selected model on full cleaned Jan-Oct dataset
    cleaning = config["cleaning"]
    full_train_clean = filter_clean_rpm(
        train_df,
        rpm_min=float(cleaning["rpm_min"]),
        rpm_max=float(cleaning["rpm_max"]),
    )
    y_full_rpm = (full_train_clean["posted_rate"] / full_train_clean["distance"]).to_numpy(dtype=float)

    print(f"\nRefitting {selected_display} on full cleaned training data ({len(full_train_clean):,} rows)...")
    final_pipeline = build_model_pipeline(selected_key, config)
    final_pipeline.fit(full_train_clean, y_full_rpm)

    val_preds = predict_posted_rates(final_pipeline, val_df)
    dec_primary_df, dec_sensitivity_df = prepare_december_inputs(dec_raw_df, train_df, val_df)
    dec_primary_preds = predict_posted_rates(final_pipeline, dec_primary_df)
    dec_sensitivity_preds = predict_posted_rates(final_pipeline, dec_sensitivity_df)

    dec_primary_out = dec_primary_df.copy()
    dec_primary_out["predicted_rate"] = np.round(dec_primary_preds, 2)
    dec_sens_out = dec_sensitivity_df.copy()
    dec_sens_out["predicted_rate"] = np.round(dec_sensitivity_preds, 2)

    _verify_and_save_outputs(val_df, val_preds, template_df, dec_raw_df, dec_primary_preds, config)
    print(f"Saved {paths['validation_predictions']} and updated {paths['december_inputs']}.")

    if not args.skip_scorer:
        print("Running official score.py verification...")
        subprocess.run(
            [
                sys.executable,
                paths["scorer_script"],
                "--predictions",
                paths["validation_predictions"],
                "--december-predictions",
                paths["december_inputs"],
                "--output-dir",
                paths["scorer_output_dir"],
            ],
            check=True,
        )

    dec_sens_mad = float(np.mean(np.abs(dec_primary_preds - dec_sensitivity_preds)))
    summary_metrics = {
        "selected_model_key": selected_key,
        "selected_model_display": selected_display,
        "train_rows_total": int(len(train_df)),
        "train_rows_clean": int(len(full_train_clean)),
        "validation_rows": int(len(val_df)),
        "val_pred_min": round(float(np.min(val_preds)), 2),
        "val_pred_mean": round(float(np.mean(val_preds)), 2),
        "val_pred_max": round(float(np.max(val_preds)), 2),
        "dec_primary_min": round(float(np.min(dec_primary_preds)), 2),
        "dec_primary_mean": round(float(np.mean(dec_primary_preds)), 2),
        "dec_primary_max": round(float(np.max(dec_primary_preds)), 2),
        "dec_sensitivity_min": round(float(np.min(dec_sensitivity_preds)), 2),
        "dec_sensitivity_mean": round(float(np.mean(dec_sensitivity_preds)), 2),
        "dec_sensitivity_max": round(float(np.max(dec_sensitivity_preds)), 2),
        "dec_sensitivity_mad": round(dec_sens_mad, 2),
        "cv_results": cv_df.to_dict(orient="records"),
        "stress_test_results": stress_df.to_dict(orient="records"),
        "slice_metrics": slice_df.to_dict(orient="records"),
    }

    if not args.skip_report:
        print("Generating freight-palette diagnostic charts and DOCX report...")
        palette = config["palette"]
        qs_info = plot_quote_signal_regime(
            train_df,
            val_df,
            figures_dir / "fig1_quote_signal_regime.png",
            palette,
        )
        summary_metrics["quote_signal_val_corrs"] = qs_info
        plot_quarter_end_surge(
            train_df,
            figures_dir / "fig2_quarter_end_surge.png",
            palette,
        )
        plot_model_comparison_and_slices(
            cv_df,
            stress_df,
            slice_df,
            selected_display,
            figures_dir / "fig3_model_comparison_slices.png",
            palette,
        )
        plot_december_curve_overlay(
            dec_primary_out,
            dec_sens_out,
            train_df,
            figures_dir / "fig4_december_curve_overlay.png",
            palette,
        )

        scorer_chart = Path(paths["scorer_output_dir"]) / "candidate_december.png"
        build_docx_report(
            Path(paths["report_path"]),
            summary_metrics,
            cv_df,
            stress_df,
            slice_df,
            figures_dir,
            scorer_chart,
        )
        print(f"Generated executive DOCX report at {paths['report_path']}.")

    total_seconds = round(time.perf_counter() - t_start, 2)
    summary_metrics["total_runtime_seconds"] = total_seconds
    with Path(paths["metrics_json"]).open("w", encoding="utf-8") as handle:
        json.dump(summary_metrics, handle, indent=2)

    print(f"\nPipeline completed in {total_seconds:.2f}s. Summary saved to {paths['metrics_json']}.")


if __name__ == "__main__":
    main()
