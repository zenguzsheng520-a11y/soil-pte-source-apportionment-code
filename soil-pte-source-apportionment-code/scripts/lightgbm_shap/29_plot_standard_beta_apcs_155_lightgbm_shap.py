# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUN_ROOT = PROJECT_DIR / "输出文件" / "标准Beta_APCS_155点机制主线"
RESULT_DIR = RUN_ROOT / "模型结果"
FIGURE_DIR = RUN_ROOT / "图件"

OOF_PATH = RESULT_DIR / "机制主线_全样点空间折外预测.csv"
OOF_METRIC_PATH = RESULT_DIR / "机制主线_全样点空间折外指标.csv"
SHAP_IMPORTANCE_PATH = RESULT_DIR / "机制主线_空间折外SHAP全局重要性.csv"

SOURCE_ORDER = ["F1", "F2", "F3", "F4", "F5"]
SOURCE_LABELS = {
    "F1": "F1  Cd-Zn industrial/traffic source",
    "F2": "F2  Hg-As deposition/agricultural source",
    "F3": "F3  Parent-material natural source",
    "F4": "F4  Cr-Cu parent-material/industrial source",
    "F5": "F5  Pb traffic-deposition source",
}
SOURCE_COLORS = {
    "F1": "#3274A1",
    "F2": "#D08C3E",
    "F3": "#4C956C",
    "F4": "#8B6BB1",
    "F5": "#C85C5C",
}
FEATURE_LABELS = {
    "PH": "pH",
    "D_Mine": "Distance to mine",
    "D_Plant": "Distance to plant",
    "D_Road": "Distance to road",
    "Elevation": "Elevation",
    "Fe_Index": "Fe index",
    "NDVI": "NDVI",
    "Slope": "Slope",
    "clay_pct": "Clay content",
    "soc_g_kg": "SOC",
    "cec_cmol_kg_0_20cm": "CEC",
    "GEE_VIIRS_avg_rad_mean": "VIIRS night light",
    "GEE_DW_fraction_bare": "Bare-land fraction",
    "GEE_DW_fraction_built": "Built-land fraction",
    "GEE_DW_fraction_crops": "Cropland fraction",
    "GEE_DW_fraction_grass": "Grassland fraction",
    "GEE_DW_fraction_shrub_and_scrub": "Shrub/scrub fraction",
    "GEE_S2_NDVI_mean": "S2 NDVI mean",
    "GEE_S2_NDVI_std": "S2 NDVI variability",
    "GEE_S2_NDBI_mean": "S2 NDBI mean",
    "GEE_S2_NDBI_p90": "S2 NDBI p90",
    "GEE_S2_BSI_mean": "S2 BSI mean",
    "GEE_ERA5_precip_mm_per_year": "Annual precipitation",
    "GEE_ERA5_potential_evaporation_mm_per_year": "Potential evaporation",
    "GEE_ERA5_surface_runoff_mm_per_year": "Surface runoff",
    "GEE_ERA5_subsurface_runoff_mm_per_year": "Subsurface runoff",
    "GEE_ERA5_soil_water_layer1": "Soil water layer 1",
    "GEE_ERA5_soil_water_layer2": "Soil water layer 2",
    "GEE_ERA5_temperature_C": "Air temperature",
    "GEE_SRTM_aspect": "Terrain aspect",
    "GEE_SRTM_hillshade": "Terrain hillshade",
    "FE_inverse1p_D_Mine": "Inverse mine distance",
    "FE_inverse1p_D_Plant": "Inverse plant distance",
    "FE_inverse1p_D_Road": "Inverse road distance",
    "FE_log1p_D_Road": "Log road distance",
    "FE_cec_x_clay": "CEC x clay",
    "FE_cec_x_soc": "CEC x SOC",
    "FE_nightlight_x_ndbi": "Night light x NDBI",
}


def feature_label(feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    return (
        feature.replace("DW_class_en_", "Land cover: ")
        .replace("geology_unit_", "Geology: ")
        .replace("soil_type_inferred_cn_", "Soil type: ")
        .replace("_", " ")
    )


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "legend.frameon": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in [
        ("png", {"dpi": 450}),
        ("svg", {}),
        ("pdf", {}),
    ]:
        fig.savefig(FIGURE_DIR / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def plot_oof_predictions() -> None:
    prediction = pd.read_csv(OOF_PATH, encoding="utf-8-sig")
    metrics = pd.read_csv(OOF_METRIC_PATH, encoding="utf-8-sig").set_index("target_short")
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.4), constrained_layout=True)
    axes_flat = axes.ravel()

    for panel_index, source in enumerate(SOURCE_ORDER):
        ax = axes_flat[panel_index]
        subset = prediction.loc[prediction["target_short"].eq(source)]
        observed = subset["observed"].to_numpy(dtype=float)
        predicted = subset["predicted"].to_numpy(dtype=float)
        lower = float(min(observed.min(), predicted.min()))
        upper = float(max(observed.max(), predicted.max()))
        padding = 0.04 * (upper - lower if upper > lower else 1.0)
        lower -= padding
        upper += padding

        ax.scatter(
            observed,
            predicted,
            s=20,
            color=SOURCE_COLORS[source],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.35,
        )
        ax.plot([lower, upper], [lower, upper], color="#555555", linewidth=1.0, linestyle="--")
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        r2 = float(metrics.loc[source, "full_spatial_oof_R2"])
        rmse_ratio = float(metrics.loc[source, "full_spatial_oof_RMSE_to_mean"])
        ax.set_title(f"{chr(97 + panel_index)}  {SOURCE_LABELS[source]}", fontsize=9, pad=7)
        ax.text(
            0.04,
            0.96,
            f"OOF R² = {r2:.3f}\nRMSE/mean = {rmse_ratio:.3f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
        )
        ax.set_xlabel("Observed source contribution")
        ax.set_ylabel("OOF prediction")

    axes_flat[-1].axis("off")
    fig.suptitle(
        "Spatial out-of-fold performance for five APCS source contributions (n = 155)",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, "图1_五来源空间OOF观测值与预测值")


def plot_shap_importance() -> None:
    importance = pd.read_csv(SHAP_IMPORTANCE_PATH, encoding="utf-8-sig")
    fig, axes = plt.subplots(5, 1, figsize=(8.2, 14.0), constrained_layout=True)

    plotting_rows = []
    for panel_index, source in enumerate(SOURCE_ORDER):
        ax = axes[panel_index]
        subset = (
            importance.loc[importance["target_short"].eq(source)]
            .sort_values("global_rank")
            .head(10)
            .sort_values("mean_abs_OOF_SHAP")
            .copy()
        )
        subset["display_feature"] = subset["feature"].map(feature_label)
        plotting_rows.append(subset)

        values = subset["mean_abs_OOF_SHAP"].to_numpy(dtype=float)
        ci_low = subset["bootstrap_CI025"].to_numpy(dtype=float)
        ci_high = subset["bootstrap_CI975"].to_numpy(dtype=float)
        xerr = np.vstack([np.maximum(values - ci_low, 0.0), np.maximum(ci_high - values, 0.0)])
        y = np.arange(len(subset))
        ax.barh(y, values, color=SOURCE_COLORS[source], alpha=0.86, height=0.68)
        ax.errorbar(
            values,
            y,
            xerr=xerr,
            fmt="none",
            ecolor="#333333",
            elinewidth=0.8,
            capsize=2.0,
            capthick=0.8,
        )
        ax.set_yticks(y, subset["display_feature"])
        ax.set_xlim(left=0.0)
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.75)
        ax.set_axisbelow(True)
        ax.set_title(f"{chr(97 + panel_index)}  {SOURCE_LABELS[source]}", fontsize=9, pad=7)
        ax.set_xlabel("Mean |OOF SHAP value| (bootstrap 95% CI)")

    plotting_data = pd.concat(plotting_rows, ignore_index=True)
    plotting_data.to_csv(FIGURE_DIR / "图2_SHAP全局重要性_绘图数据.csv", index=False, encoding="utf-8")
    fig.suptitle(
        "Source-specific environmental drivers from spatial out-of-fold SHAP",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig, "图2_五来源空间OOF_SHAP全局重要性")


def validate_outputs() -> None:
    expected = [
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.png",
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.svg",
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.pdf",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.png",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.svg",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.pdf",
    ]
    for path in expected:
        if not path.exists() or path.stat().st_size < 5_000:
            raise ValueError(f"Figure output is missing or unexpectedly small: {path}")


def main() -> None:
    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_oof_predictions()
    plot_shap_importance()
    validate_outputs()
    print(FIGURE_DIR)


if __name__ == "__main__":
    main()
