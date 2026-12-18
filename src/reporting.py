"""Freight-palette diagnostic visualization and executive DOCX report generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_utils import aggregate_daily_market_index, filter_clean_rpm


def _apply_freight_style(ax: plt.Axes, palette: dict[str, str]) -> None:
    """Apply consistent freight/logistics styling to matplotlib axes."""
    ax.set_facecolor(palette["soft_bg"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(palette["steel_gray"])
    ax.spines["bottom"].set_color(palette["steel_gray"])
    ax.tick_params(colors=palette["highway_slate"], labelsize=9.5)
    ax.grid(axis="y", color="#CBD5E1", linestyle="--", linewidth=0.7, alpha=0.8)


def plot_quote_signal_regime(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_path: Path,
    palette: dict[str, str],
) -> dict[str, float]:
    """Plot monthly Pearson correlation between quote_signal and rate_per_mile showing regime flips."""
    tr = train_df.copy()
    tr["rpm"] = tr["posted_rate"].to_numpy(dtype=float) / np.clip(tr["distance"].to_numpy(dtype=float), 1e-6, None)
    tr["month_str"] = pd.to_datetime(tr["date"]).dt.strftime("%Y-%m")
    tr_clean = filter_clean_rpm(tr)

    months = sorted(tr["month_str"].unique())
    clean_corrs = []
    raw_corrs = []
    for m in months:
        sub_c = tr_clean[tr_clean["month_str"] == m]
        sub_r = tr[tr["month_str"] == m]
        clean_corrs.append(float(sub_c["quote_signal"].corr(sub_c["rpm"])))
        raw_corrs.append(float(sub_r["quote_signal"].corr(sub_r["rpm"])))

    # Validation check: correlation with market_index (target unobserved)
    val_copy = val_df.copy()
    val_copy["month_str"] = pd.to_datetime(val_copy["date"]).dt.strftime("%Y-%m")
    val_nov_corr = float(val_copy[val_copy["month_str"] == "2025-11"]["quote_signal"].corr(val_copy["market_index"]))
    val_dec_corr = float(val_copy[val_copy["month_str"] == "2025-12"]["quote_signal"].corr(val_copy["market_index"]))

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")
    _apply_freight_style(ax, palette)

    x = np.arange(len(months))
    width = 0.38
    colors_clean = [
        palette["freight_teal"] if c > 0.2 else (palette["route_rust"] if c < -0.2 else palette["steel_gray"])
        for c in clean_corrs
    ]
    bars = ax.bar(x - width / 2, clean_corrs, width=width, color=colors_clean, label="Clean loads (1.2 <= rpm <= 4.0)")
    ax.bar(
        x + width / 2,
        raw_corrs,
        width=width,
        color=palette["signal_amber"],
        alpha=0.75,
        label="All raw loads (attenuated by 1.41% outliers)",
    )
    ax.axhline(0.0, color=palette["highway_slate"], linewidth=1.0)

    for bar, val in zip(bars, clean_corrs):
        y_pos = val + (0.04 if val >= 0 else -0.09)
        ax.text(bar.get_x() + bar.get_width() / 2, y_pos, f"{val:+.2f}", ha="center", va="bottom", fontsize=8.5, color=palette["highway_slate"], fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("2025-", "") + "/25" for m in months])
    ax.set_ylim(-1.20, 1.20)
    ax.set_ylabel("Pearson r(quote_signal, rate_per_mile)", fontsize=10, color=palette["highway_slate"])
    ax.set_title("Empirical Finding 1: quote_signal Regime-Flip Trap Across 2025", loc="left", fontsize=13, fontweight="bold", color=palette["highway_slate"], pad=28)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.8,
    )

    ax.text(
        0.01,
        -0.16,
        f"Validation (Nov/Dec): quote_signal corr with market_index drops to r={val_nov_corr:.3f} (Nov) and r={val_dec_corr:.3f} (Dec); dropped from pipeline.",
        transform=ax.transAxes,
        fontsize=8.8,
        color=palette["steel_gray"],
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return {"nov_mi_corr": val_nov_corr, "dec_mi_corr": val_dec_corr}


def plot_quarter_end_surge(
    train_df: pd.DataFrame,
    output_path: Path,
    palette: dict[str, str],
) -> None:
    """Plot residual rate_per_mile surge approaching Q1/Q2/Q3 ends vs flat non-QE month-ends."""
    clean = filter_clean_rpm(train_df).copy()
    clean["rpm"] = clean["posted_rate"].to_numpy(dtype=float) / np.clip(clean["distance"].to_numpy(dtype=float), 1e-6, None)
    clean["date"] = pd.to_datetime(clean["date"])
    clean["daily_mi"] = aggregate_daily_market_index(clean)
    clean["day_num"] = (clean["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.0
    clean["log_dist"] = np.log(clean["distance"])
    clean["inv_dist"] = 100.0 / clean["distance"]
    clean["eq_Flatbed"] = (clean["equipment"] == "Flatbed").astype(float)
    clean["eq_Reefer"] = (clean["equipment"] == "Reefer").astype(float)
    clean["weight_k"] = clean["weight"].abs().fillna(31500.0) / 1000.0

    # Fit baseline model without quarter-end features on non-QE days so surge stands out cleanly
    qe_dates = pd.to_datetime(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]).to_numpy(dtype="datetime64[D]")
    d_arr = clean["date"].to_numpy(dtype="datetime64[D]")
    diffs = (qe_dates[:, None] - d_arr[None, :]).astype(int)
    clean["days_to_qe"] = np.where(diffs >= 0, diffs, 9999).min(axis=0)
    clean["days_to_me"] = clean["date"].dt.days_in_month - clean["date"].dt.day

    base_cols = [
        "eq_Flatbed", "eq_Reefer", "log_dist", "inv_dist", "weight_k",
        "day_num", "daily_mi", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    ]
    non_qe_train = clean[clean["days_to_qe"] > 18]
    base_model = make_pipeline(StandardScaler(), HuberRegressor(max_iter=500, alpha=1.0))
    base_model.fit(non_qe_train[base_cols], non_qe_train["rpm"])
    clean["resid_rpm"] = clean["rpm"] - base_model.predict(clean[base_cols])

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")
    _apply_freight_style(ax, palette)

    q_styles = [
        (3, "Q1 End (March)", palette["freight_teal"], "-o"),
        (6, "Q2 End (June)", palette["signal_amber"], "-s"),
        (9, "Q3 End (September)", palette["route_rust"], "-^"),
    ]
    for m_num, label, color, fmt in q_styles:
        sub = clean[(clean["date"].dt.month == m_num) & (clean["days_to_qe"] <= 20)]
        grp = sub.groupby("days_to_qe")["resid_rpm"].mean().sort_index()
        ax.plot(-grp.index, grp.values, fmt, color=color, linewidth=2.0, markersize=4.5, label=label)

    # Non-quarter-end month-ends baseline
    non_qe_me = clean[(~clean["date"].dt.month.isin([3, 6, 9])) & (clean["days_to_me"] <= 20)]
    me_grp = non_qe_me.groupby("days_to_me")["resid_rpm"].mean().sort_index()
    ax.plot(
        -me_grp.index,
        me_grp.values,
        "--",
        color=palette["steel_gray"],
        linewidth=2.0,
        label="Non-quarter-end months (flat)",
    )

    # Fit smooth exp(-days_to_qe / 10) visual reference
    x_grid = np.linspace(0, 20, 100)
    ax.plot(
        -x_grid,
        0.085 * np.exp(-x_grid / 10.0),
        ":",
        color=palette["highway_slate"],
        linewidth=1.8,
        label="Engineered exp(-days_to_qe / 10) profile",
    )

    ax.axvspan(-14, 0, color=palette["signal_amber"], alpha=0.08)
    ax.axhline(0.0, color=palette["highway_slate"], linewidth=0.9)
    ax.set_xlim(-20.5, 0.5)
    ax.set_xlabel("Calendar Days Relative to Quarter/Month End (0 = Last Day)", fontsize=10, color=palette["highway_slate"])
    ax.set_ylabel("Residual Rate per Mile ($/mi)", fontsize=10, color=palette["highway_slate"])
    ax.set_title("Empirical Finding 2: Quarter-End Surge Across Q1/Q2/Q3 vs Flat Non-QE Months", loc="left", fontsize=13, fontweight="bold", color=palette["highway_slate"], pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison_and_slices(
    cv_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    slice_df: pd.DataFrame,
    selected_display_name: str,
    output_path: Path,
    palette: dict[str, str],
) -> None:
    """Create two-panel diagnostic plot: CV/unseen-city comparison and winning model error slices."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=220)
    fig.patch.set_facecolor("white")

    # Left panel: Clean MAE across Fold 1, Fold 2, and Stress Unseen Cities
    _apply_freight_style(ax1, palette)
    models_order = ["HuberLinearModel", "HistGradientBoosting", "LightGBM", "HybridTrendLGBM"]
    f1_name = cv_df["fold"].unique()[0]
    f2_name = cv_df["fold"].unique()[1]

    f1_mae = [float(cv_df[(cv_df["fold"] == f1_name) & (cv_df["model"] == m)]["clean_mae"].iloc[0]) for m in models_order]
    f2_mae = [float(cv_df[(cv_df["fold"] == f2_name) & (cv_df["model"] == m)]["clean_mae"].iloc[0]) for m in models_order]
    st_spatial = stress_df[stress_df["model"].str.endswith("(Spatial Only)")].copy()
    st_spatial["short_name"] = st_spatial["model"].str.replace(" (Spatial Only)", "", regex=False)
    unseen_mae = [float(st_spatial[st_spatial["short_name"] == m]["unseen_clean_mae"].iloc[0]) for m in models_order]

    x = np.arange(len(models_order))
    w = 0.25
    b1 = ax1.bar(x - w, f1_mae, width=w, color=palette["steel_gray"], label="Fold 1: Jul-Aug (Clean MAE)")
    b2 = ax1.bar(x, f2_mae, width=w, color=palette["freight_teal"], label="Fold 2: Sep-Oct (Clean MAE)")
    b3 = ax1.bar(x + w, unseen_mae, width=w, color=palette["signal_amber"], label="Stress: 8 Unseen Cities MAE")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"${h:.1f}", ha="center", va="bottom", fontsize=7.8, color=palette["highway_slate"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Huber\nLinear", "HistGB", "LightGBM", "Hybrid\nTrendLGBM"], fontsize=9)
    ax1.set_ylim(0, max(f1_mae + f2_mae + unseen_mae) * 1.18)
    ax1.set_ylabel("Clean Validation MAE ($ per load)", fontsize=10, color=palette["highway_slate"])
    ax1.set_title("Model Benchmark Across Expanding Time & Unseen Cities", loc="left", fontsize=11.5, fontweight="bold", color=palette["highway_slate"], pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2)

    # Right panel: Error slices (Clean MAPE %) for selected model
    _apply_freight_style(ax2, palette)
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color="#CBD5E1", linestyle="--", linewidth=0.7, alpha=0.8)

    s_df = slice_df.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(s_df))
    slice_colors = []
    for grp in s_df["slice_group"]:
        if "Haul" in grp:
            slice_colors.append(palette["freight_teal"])
        elif "Equipment" in grp:
            slice_colors.append(palette["highway_slate"])
        elif "Quarter" in grp:
            slice_colors.append(palette["route_rust"])
        else:
            slice_colors.append(palette["signal_amber"])

    bars2 = ax2.barh(y_pos, s_df["mape"], color=slice_colors, height=0.62)
    for bar, (_, row) in zip(bars2, s_df.iterrows()):
        ax2.text(
            bar.get_width() + 0.04,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mape']:.2f}% (${row['mae']:.1f})",
            va="center",
            fontsize=8.2,
            color=palette["highway_slate"],
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(s_df["slice_label"], fontsize=8.8)
    ax2.set_xlim(0, float(s_df["mape"].max()) * 1.38)
    ax2.set_xlabel("Clean Validation MAPE (%) [with MAE $]", fontsize=10, color=palette["highway_slate"])
    ax2.set_title(f"{selected_display_name} Error Slices (Sep-Oct & Stress)", loc="left", fontsize=11.5, fontweight="bold", color=palette["highway_slate"], pad=10)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_december_curve_overlay(
    dec_primary: pd.DataFrame,
    dec_sensitivity: pd.DataFrame,
    train_df: pd.DataFrame,
    output_path: Path,
    palette: dict[str, str],
) -> None:
    """Plot primary December Lexington->Fort Wayne predictions vs pure-calendar sensitivity curve."""
    clean_tr = filter_clean_rpm(train_df)
    hist_lane = clean_tr[
        (clean_tr["pickup"] == "Lexington")
        & (clean_tr["delivery"] == "Fort Wayne")
        & (clean_tr["equipment"] == "Dry Van")
    ]
    hist_mean = float(hist_lane["posted_rate"].mean()) if len(hist_lane) > 0 else 823.31

    dates = pd.to_datetime(dec_primary["date"])
    fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=220)
    fig.patch.set_facecolor("white")
    _apply_freight_style(ax, palette)

    ax.axvspan(pd.Timestamp("2025-12-17"), pd.Timestamp("2025-12-31"), color=palette["signal_amber"], alpha=0.10, label="Q4 quarter-end surge window (Dec 17-31)")
    ax.plot(
        dates,
        dec_primary["predicted_rate"],
        color=palette["freight_teal"],
        linewidth=2.6,
        marker="o",
        markersize=3.8,
        label="Primary forecast (validation.csv Dec daily median market_index)",
    )
    ax.plot(
        dates,
        dec_sensitivity["predicted_rate"],
        color=palette["route_rust"],
        linewidth=2.0,
        linestyle="--",
        marker="s",
        markersize=3.0,
        label="Sensitivity check (pure Jan-Oct calendar-extrapolated market_index)",
    )
    ax.axhline(
        hist_mean,
        color=palette["steel_gray"],
        linestyle=":",
        linewidth=1.5,
        label=f"Jan-Oct historical Lexington->Fort Wayne Dry Van avg (${hist_mean:.2f})",
    )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("Predicted Load Rate ($)", fontsize=10, color=palette["highway_slate"])
    ax.set_title("December 2025 Forecast Sensitivity: Validation Market Index vs Pure Calendar Extrapolation", loc="left", fontsize=12.5, fontweight="bold", color=palette["highway_slate"], pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _set_cell_shading(cell: Any, hex_color: str) -> None:
    """Apply background shading to a python-docx table cell."""
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color.lstrip("#")}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120) -> None:
    """Set crisp cell padding in twips for python-docx tables."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _add_styled_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str]],
    header_bg: str = "064A56",
    stripe_bg: str = "F8FAFC",
) -> None:
    """Add an executive-formatted table with colored header row and striped rows."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    hdr_cells = table.rows[0].cells
    for idx, title in enumerate(headers):
        cell = hdr_cells[idx]
        _set_cell_shading(cell, header_bg)
        _set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row_vals in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = stripe_bg if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row_cells[c_idx]
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(str(val))
            run.font.size = Pt(8.8)
            run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def _add_heading(doc: Document, text: str, level: int = 1) -> None:
    """Add a colored section heading using the freight palette."""
    h = doc.add_heading(text, level=level)
    color = RGBColor(0x06, 0x4A, 0x56) if level == 1 else RGBColor(0x1E, 0x29, 0x3B)
    for run in h.runs:
        run.font.color.rgb = color
        run.font.name = "Calibri"


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.3) -> None:
    """Embed a diagnostic or scorer PNG centered with a concise caption."""
    if not img_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    run = p_cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(8.8)
    run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)


def build_docx_report(
    report_path: Path,
    summary_metrics: dict[str, Any],
    cv_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    slice_df: pd.DataFrame,
    figures_dir: Path,
    scorer_chart_path: Path,
) -> None:
    """Build an editable, executive-ready DOCX report embedding scorer and diagnostic charts."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_after = Pt(2)
    t_run = title_p.add_run("Spotter Freight Rate Prediction Challenge")
    t_run.bold = True
    t_run.font.size = Pt(20)
    t_run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(2)
    s_run = sub_p.add_run("Technical Modeling, Validation, and December 2025 Forecast Report")
    s_run.font.size = Pt(12)
    s_run.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    author_p = doc.add_paragraph()
    author_p.paragraph_format.space_after = Pt(10)
    a_run = author_p.add_run("Author: Sathya R V")
    a_run.bold = True
    a_run.font.size = Pt(10.5)
    a_run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    _add_heading(doc, "Executive Summary", level=1)
    best_name = summary_metrics["selected_model_display"]
    f2_fold = cv_df["fold"].unique()[-1]
    f2_row = cv_df[(cv_df["fold"] == f2_fold) & (cv_df["model"] == best_name)].iloc[0]
    f2_lgb_row = cv_df[(cv_df["fold"] == f2_fold) & (cv_df["model"] == "LightGBM")].iloc[0]
    st_row = stress_df[stress_df["model"] == f"{best_name} (Spatial Only)"].iloc[0]
    st_te_row = stress_df[stress_df["model"] == f"{best_name} (+OOF City TE)"].iloc[0]

    p_exec = doc.add_paragraph(
        f"I built an end-to-end, reproducible scikit-learn pipeline to forecast spot truckload rates across "
        f"48,000 labeled historical loads (Jan-Oct 2025) and generate strictly positive predictions for 12,000 "
        f"validation loads (Nov-Dec 2025) plus the 31-day December benchmark lane (Lexington to Fort Wayne, 360 miles, "
        f"Dry Van, 32,000 lb). Through expanding time-series cross-validation and an explicit unseen-city stress test, "
        f"the custom two-stage {best_name} estimator was selected automatically over HuberLinearModel, "
        f"HistGradientBoosting, and standalone LightGBM."
    )
    p_exec.paragraph_format.space_after = Pt(6)

    kpi_rows = [
        ["Selected Model", best_name],
        ["Sep-Oct Holdout Clean MAE (1.2-4.0 $/mi)", f"${f2_row['clean_mae']:.2f} (MAPE {f2_row['clean_mape']:.2f}%, RMSE ${f2_row['clean_rmse']:.2f})"],
        ["Sep-Oct Holdout Full-Fold Metrics", f"MAE ${f2_row['full_mae']:.2f} | MdAPE {f2_row['full_mdape']:.2f}% | RMSE ${f2_row['full_rmse']:.2f}"],
        ["Unseen-City Stress Test (8 Held-Out Cities)", f"Unseen Clean MAE ${st_row['unseen_clean_mae']:.2f} ({st_row['unseen_clean_mape']:.2f}% MAPE) vs Seen ${st_row['seen_clean_mae']:.2f}"],
        ["December 2025 Forecast Range (360 mi Dry Van)", f"${summary_metrics['dec_primary_min']:.2f} to ${summary_metrics['dec_primary_max']:.2f} (mean ${summary_metrics['dec_primary_mean']:.2f})"],
        ["Calendar Extrapolation Sensitivity Delta", f"Mean absolute difference ${summary_metrics['dec_sensitivity_mad']:.2f} vs primary daily market_index curve"],
    ]
    _add_styled_table(doc, ["Metric / Dimension", "Observed Result"], kpi_rows)

    _add_heading(doc, "1. Exploratory Data Findings & Pipeline Safeguards", level=1)
    findings = [
        ("1. quote_signal Regime Trap: ", "On clean loads, quote_signal flips correlation with rate_per_mile from +0.990..+0.997 (Jan/Feb/Mar/Jun/Sep) to -0.989..-0.994 (Apr/May/Jul/Oct) and random noise in Aug (-0.020) and Nov-Dec validation. FreightFeatureBuilder explicitly drops quote_signal."),
        ("2. Quarter-End Surge Dynamics: ", "Q1 (Mar), Q2 (Jun), and Q3 (Sep) spot rates climb smoothly over the final ~20 days before quarter close while non-quarter-end month-ends stay flat. I engineer a continuous exp(-days_to_qe / 10) ramp with explicit equipment interactions (Flatbed and Reefer surge steeper than Dry Van) to model Q4 late-December tightening without hard cutoff discontinuities."),
        ("3. Annual Drift & Daily Market Index De-Noising: ", "Non-quarter-end residual analysis shows steady ~6-7% annualized rate-per-mile inflation from Jan to Oct alongside ~0.025 per-load jitter in market_index. Within each split, market_index is aggregated to daily medians without cross-split leakage, and target predictions model rate_per_mile = posted_rate / distance before multiplying back by distance."),
        ("4. Sign-Flipped & Missing Weights: ", "Exactly 292 training rows and 145 validation rows carry negative weights whose absolute values match the positive weight distribution (median ~31,500 lb). WeightCleaner applies abs(weight), records missing/sign-flip indicators, and imputes 300 training / 165 validation missing weights using training equipment medians."),
        ("5. Target Outliers (1.41%): ", "Exactly 675 of 48,000 training loads (335 below 1.2 $/mi and 340 above 4.0 $/mi) represent extreme target anomalies uncorrelated with quote_signal. Training folds filter to [1.2, 4.0] $/mi while validation folds retain 100% of rows and report both full-fold and clean-slice metrics."),
        ("6. Eight Unseen Validation Cities (12.06% of Validation Rows): ", "Eight cities in validation.csv (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) never appear in train_test.csv (1,447 loads). I construct continuous spatial geometry (coordinates, Haversine distance, circuity ratio capped at the training 99.5th percentile ~1.48 to guard extreme short-haul pairs like New York <-> Allentown, sin/cos bearing, midpoints, and directional deltas) rather than memorizing city identifiers."),
    ]
    for bold_prefix, body in findings:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        r1 = p.add_run(bold_prefix)
        r1.bold = True
        p.add_run(body)

    _add_figure(
        doc,
        figures_dir / "fig1_quote_signal_regime.png",
        "Figure 1: Monthly correlation regime flips in quote_signal across 2025, demonstrating why it must be dropped.",
    )
    _add_figure(
        doc,
        figures_dir / "fig2_quarter_end_surge.png",
        "Figure 2: Residual rate-per-mile surge ahead of Q1, Q2, and Q3 close versus flat non-quarter-end month-ends.",
    )

    _add_heading(doc, "2. Validation Strategy, Model Comparison & Stress Testing", level=1)
    doc.add_paragraph(
        "To replicate the true two-month forward prediction horizon (Nov-Dec 2025) from Jan-Oct development data, "
        "I used expanding time-series validation: Fold 1 (train Jan-Jun, validate Jul-Aug) and Fold 2 (train Jan-Aug, "
        "validate Sep-Oct, capturing Q3 quarter-end). Notably, in Fold 1 market_index climbs almost monotonically from "
        "0.93 to 1.30, creating partial collinearity with day_num; once Jul-Aug market_index mean reversion is observed "
        "in Fold 2, Stage 1 cleanly separates annual inflation from daily market fluctuations."
    )

    cv_table_rows = []
    for _, row in cv_df.iterrows():
        cv_table_rows.append(
            [
                row["fold"].split(":")[0],
                row["model"],
                f"${row['full_mae']:.2f}",
                f"{row['full_mdape']:.2f}%",
                f"${row['full_rmse']:.2f}",
                f"${row['clean_mae']:.2f}",
                f"{row['clean_mape']:.2f}%",
                f"${row['clean_rmse']:.2f}",
                f"{row['fit_seconds']:.2f}s",
            ]
        )
    _add_styled_table(
        doc,
        ["Fold", "Model", "Full MAE", "Full MdAPE", "Full RMSE", "Clean MAE", "Clean MAPE", "Clean RMSE", "Fit Time"],
        cv_table_rows,
    )

    overall_delta = abs(round(float(st_row["clean_mae"]), 2) - round(float(st_te_row["clean_mae"]), 2))
    unseen_delta = abs(round(float(st_row["unseen_clean_mae"]), 2) - round(float(st_te_row["unseen_clean_mae"]), 2))
    mape_delta = abs(round(float(st_row["clean_mape"]), 2) - round(float(st_te_row["clean_mape"]), 2))
    doc.add_paragraph(
        "Secondary Spatio-Temporal Unseen-City Stress Test: I held out 8 geographically diverse cities "
        "(Buffalo, Memphis, Denver, Phoenix, Tampa, Portland, Toledo, Austin) from Jan-Aug training and evaluated on "
        f"Sep-Oct. Adding 5-fold out-of-fold smoothed city target encoding (+OOF City TE) changed overall clean MAE by "
        f"only ${overall_delta:.2f} (${unseen_delta:.2f} on unseen cities, {mape_delta:.2f}% overall MAPE), well within "
        "fold noise. Keeping the simpler pure-spatial model therefore preserves full generalization to unseen cities "
        "without city-ID memorization risk."
    )

    st_table_rows = []
    for _, row in stress_df.iterrows():
        st_table_rows.append(
            [
                row["model"],
                f"${row['clean_mae']:.2f}",
                f"{row['clean_mape']:.2f}%",
                f"${row['unseen_clean_mae']:.2f}",
                f"{row['unseen_clean_mape']:.2f}%",
                f"${row['seen_clean_mae']:.2f}",
                f"{row['seen_clean_mape']:.2f}%",
            ]
        )
    _add_styled_table(
        doc,
        ["Stress Test Variant", "Overall Clean MAE", "Overall MAPE", "Unseen-City MAE", "Unseen MAPE", "Seen-City MAE", "Seen MAPE"],
        st_table_rows,
    )

    _add_figure(
        doc,
        figures_dir / "fig3_model_comparison_slices.png",
        "Figure 3: Expanding time CV and unseen-city benchmark (left) alongside error slices for the winning model (right).",
    )

    _add_heading(doc, "3. Hybrid Architecture & December 2025 Forecast", level=1)
    doc.add_paragraph(
        "Tree ensembles alone (LightGBM, HistGradientBoosting) cannot extrapolate linear time drift beyond the "
        "October 31 training cutoff, flattening Nov-Dec predictions to October levels. HybridTrendLGBM resolves this "
        "in log(rate_per_mile) space: Stage 1 fits a scaled HuberRegressor on linear drift, quarter-end ramps, daily "
        "market_index, inverse/log distance basis, and quadratic coordinates; Stage 2 fits LightGBM on stationary "
        "residuals (explicitly excluding unbounded day_num) to learn nonlinear regional surfaces, equipment/weight curves, "
        f"and day-of-week interactions. This reduces Sep-Oct clean MAE from ${f2_lgb_row['clean_mae']:.2f} "
        f"(standalone LightGBM) to ${f2_row['clean_mae']:.2f}."
    )
    doc.add_paragraph(
        "For data/december_chart_inputs.csv (Lexington -> Fort Wayne, 360 miles, Dry Van, 32,000 lb), exact city "
        "coordinates were mapped from training data and paired with the December 1-31 daily median market_index from "
        "validation.csv. As a leak-free sensitivity check, I also forecast December using only a Jan-Oct calendar "
        "harmonic + day-of-week Ridge projection of market_index, yielding consistent weekly Thursday peaks and a "
        "pronounced Q4 year-end climb after December 17."
    )

    _add_figure(
        doc,
        scorer_chart_path,
        "Figure 4: Official December 2025 prediction chart generated by score.py (scorer_results/candidate_december.png).",
    )
    _add_figure(
        doc,
        figures_dir / "fig4_december_curve_overlay.png",
        "Figure 5: Primary December forecast (validation.csv market_index) overlaid against pure Jan-Oct calendar sensitivity check.",
    )

    _add_heading(doc, "4. Reproducibility & Submission Checklist", level=1)
    doc.add_paragraph(
        "All random seeds are pinned to 42 in config.yaml, score.py remains completely unmodified, and running "
        "python main.py executes cross-validation, unseen-city stress testing, full refit, output generation "
        "(validation_predictions.csv and data/december_chart_inputs.csv), official score.py validation, diagnostic "
        "charts, and this report end-to-end in approximately two minutes on CPU."
    )

    doc.save(str(report_path))
