# Spotter Freight Rate Prediction Challenge

End-to-end machine learning pipeline for forecasting spot truckload freight rates (`posted_rate`) across 48,000 labeled historical loads (Jan-Oct 2025) and 12,000 validation loads (Nov-Dec 2025), including the 31-day December benchmark lane (`Lexington -> Fort Wayne`, 360 miles, Dry Van, 32,000 lb).

---

## Key Empirical Findings and Safeguards

1. **`quote_signal` Regime Trap**: On clean loads (`1.2 <= rate_per_mile <= 4.0`), `quote_signal` flips Pearson correlation from `+0.99` (Jan, Feb, Mar, Jun, Sep) to `-0.99` (Apr, May, Jul, Oct) and collapses to random noise in August (`r = -0.02`) and Nov-Dec validation (`r = -0.038` / `-0.023` against `market_index`). `FreightFeatureBuilder` explicitly drops `quote_signal`.

<p align="center">
  <img src="artifacts/figures/fig1_quote_signal_regime.png" width="840" alt="Monthly Pearson correlation between quote_signal and rate_per_mile across 2025 showing sign flips and noise" />
  <br />
  <sub><em>Figure 1: Monthly correlation regime flips in quote_signal across 2025, demonstrating why the feature must be dropped prior to modeling.</em></sub>
</p>

2. **Quarter-End Surge Dynamics**: Rates climb smoothly over the final ~20 days of Q1 (Mar), Q2 (Jun), and Q3 (Sep) while non-quarter-end month-ends stay flat. A continuous `exp(-days_to_qe / 10)` ramp paired with explicit `equipment * quarter_end` interactions captures steeper Flatbed and Reefer late-December tightening without hard cutoff discontinuities.

<p align="center">
  <img src="artifacts/figures/fig2_quarter_end_surge.png" width="840" alt="Residual rate-per-mile surge across Q1, Q2, and Q3 quarter-ends compared against flat non-quarter-end months" />
  <br />
  <sub><em>Figure 2: Residual rate-per-mile tightening ahead of Q1, Q2, and Q3 closes versus flat non-quarter-end month-ends and the continuous tau=10 exponential profile.</em></sub>
</p>

3. **Extrapolatable Trend and Daily `market_index` De-Noising**: Per-load `market_index` carries roughly `0.025` iid jitter, so aggregating by daily median strictly within each split recovers the clean daily market signal without leakage. Modeling `rate_per_mile = posted_rate / distance` in log space with our two-stage `HybridTrendLGBM` lets Stage 1 (`HuberRegressor`) extrapolate annual drift beyond October while Stage 2 (`LightGBM`) fits stationary nonlinear spatial, equipment, and weight residuals.

4. **Data Cleaning and Unseen Cities**: `WeightCleaner` recovers `292` training and `145` validation sign-flipped negative weights via `abs(weight)` and imputes missing entries using training equipment medians. Extreme target outliers (`1.41%` outside `[1.2, 4.0]` $/mi) are filtered only on training folds, while continuous spatial geometry (coordinates, Haversine miles, `0.995`-quantile-capped circuity ratio, `sin`/`cos` bearing, midpoints, and directional deltas) generalizes across the 8 unseen validation cities (`12.06%` of validation loads).

---

## Validation Design and Model Benchmark

Validation mirrors the two-month Nov-Dec forecast horizon using expanding time-series splits (`Fold 1: Jan-Jun -> Jul-Aug`, `Fold 2: Jan-Aug -> Sep-Oct` covering Q3 close) alongside an unseen-city spatio-temporal stress test holding out 8 geographically diverse cities (`Buffalo`, `Memphis`, `Denver`, `Phoenix`, `Tampa`, `Portland`, `Toledo`, `Austin`).

| Validation Split | Model | Full MAE | Full MdAPE | Clean MAE | Clean MAPE | Clean RMSE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Fold 1 (`Jan-Jun -> Jul-Aug`) | `HuberLinearModel` | $103.39 | 1.95% | $51.44 | 2.23% | $72.07 |
| Fold 1 (`Jan-Jun -> Jul-Aug`) | `HistGradientBoosting` | $105.80 | 2.03% | $53.87 | 2.33% | $76.13 |
| Fold 1 (`Jan-Jun -> Jul-Aug`) | `LightGBM` | $102.96 | 1.95% | $50.98 | 2.22% | $71.19 |
| Fold 1 (`Jan-Jun -> Jul-Aug`) | **`HybridTrendLGBM`** | **$94.76** | **1.63%** | **$42.69** | **1.84%** | **$60.28** |
| Fold 2 (`Jan-Aug -> Sep-Oct`) | `HuberLinearModel` | $100.39 | 1.63% | $44.35 | 1.92% | $66.44 |
| Fold 2 (`Jan-Aug -> Sep-Oct`) | `HistGradientBoosting` | $102.63 | 1.75% | $46.64 | 1.99% | $67.05 |
| Fold 2 (`Jan-Aug -> Sep-Oct`) | `LightGBM` | $101.26 | 1.69% | $45.24 | 1.90% | $64.97 |
| Fold 2 (`Jan-Aug -> Sep-Oct`) | **`HybridTrendLGBM`** | **$91.12** | **1.29%** | **$34.98** | **1.49%** | **$50.40** |

In the 8-city stress test, pure-spatial `HybridTrendLGBM` achieves `$39.10` unseen-city clean MAE (`1.62%` MAPE) versus `$34.47` seen-city clean MAE (`1.48%` MAPE), outperforming standalone `LightGBM` (`$48.19` unseen MAE) and `HistGradientBoosting` (`$49.11` unseen MAE). Adding 5-fold out-of-fold smoothed city target encoding changed overall clean MAE by only `$0.14` (`$0.39` on unseen cities, `0.01%` overall MAPE), confirming that continuous spatial geometry generalizes without city-ID memorization.

<p align="center">
  <img src="artifacts/figures/fig3_model_comparison_slices.png" width="840" alt="Expanding CV and unseen-city MAE comparison across four models alongside HybridTrendLGBM error slices" />
  <br />
  <sub><em>Figure 3: Expanding time-series and unseen-city benchmark (left) paired with HybridTrendLGBM clean MAPE and MAE error slices across haul lengths, equipment, quarter-end regime, and city novelty (right).</em></sub>
</p>

---

## December 2025 Benchmark Forecast

For `data/december_chart_inputs.csv` (`Lexington -> Fort Wayne`, 360 miles, Dry Van, 32,000 lb), training coordinates are mapped deterministically and paired with December daily median `market_index` from `validation.csv`. Predicted load rates range from `$832.49` to `$874.83` (mean `$851.42`), capturing both weekly mid-week peaks and the late-December Q4 surge. A leak-free sensitivity check forecasting December `market_index` solely from a Jan-Oct calendar harmonic + day-of-week Ridge model tracks parallel dynamics with a `$11.04` mean absolute difference (`$820.79` to `$865.68`).

<p align="center">
  <img src="scorer_results/candidate_december.png" width="840" alt="Official December 2025 predicted load rate curve for Lexington to Fort Wayne generated by score.py" />
  <br />
  <sub><em>Figure 4: Official December 2025 predicted load rate chart generated by unmodified score.py (scorer_results/candidate_december.png).</em></sub>
</p>

<p align="center">
  <img src="artifacts/figures/fig4_december_curve_overlay.png" width="840" alt="Primary December forecast overlaid against the pure Jan-Oct calendar sensitivity forecast" />
  <br />
  <sub><em>Figure 5: Primary December forecast using validation daily median market_index overlaid with the pure Jan-Oct calendar-extrapolated sensitivity check.</em></sub>
</p>

---

## Repository Layout

- `config.yaml`: Paths, outlier bounds, expanding CV splits, unseen-city stress test settings, model hyperparameters, and freight color palette.
- `data/`: Input CSV datasets (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`).
- `notebooks/eda.ipynb`: Executed exploratory notebook verifying all six empirical data and leakage findings.
- `src/`: Modular Python package (`data_utils.py`, `features.py`, `models.py`, `validation.py`, `reporting.py`).
- `main.py`: Single CLI entry point orchestrating cross-validation, stress testing, model selection, full refit, predictions, scorer verification, diagnostic figures, and DOCX report generation.
- `score.py`: Official challenge validator and December chart generator (unmodified).
- `artifacts/`: Generated `cv_results.csv`, `stress_test_results.csv`, `slice_metrics.csv`, `metrics.json`, and `figures/`.
- `scorer_results/`: Official scorer chart output (`candidate_december.png`).
- `report/Spotter_Freight_Rate_Report.docx`: Executive technical report embedding diagnostic plots and `scorer_results/candidate_december.png`.

---

## Setup and Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the full pipeline end-to-end (CV, stress test, refit, predictions, official `score.py` verification, diagnostic charts, and DOCX report in approximately two minutes on CPU):

```bash
python main.py
```

Optional CLI flags:

- `--config path/to/config.yaml`: Use a custom configuration file.
- `--skip-report`: Skip generating diagnostic plots and the DOCX report.
- `--skip-scorer`: Skip running `score.py` automatically after writing predictions.

Verify predictions independently with the unmodified scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
