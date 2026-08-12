# -*- coding: utf-8 -*-
"""Mechanism-first APCS-MLR -> LightGBM -> out-of-fold SHAP analysis.

No receptor-metal concentration or parent-metal offset is used as a predictor.
Predictive metrics are guardrails for interpretation, not optimization targets.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from mandatory_feature_selector import MandatoryPlusSelectKBest


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 20260703
CV_SPLITS = 5
BOOTSTRAP_REPEATS = 500
TOP_FEATURE_COUNT = 10

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "输出文件"
RESULT_DIR = OUTPUT_DIR / "模型结果"
QC_DIR = OUTPUT_DIR / "质量控制"
MODEL_DIR = OUTPUT_DIR / "模型文件"
PIPELINE_FILE = SCRIPT_DIR / "11_integrate_auxiliary_and_xgboost.py"
FEATURE_ENGINEERING_FILE = SCRIPT_DIR / "15_conditional_environment_mechanism_pipeline.py"
SOM_LABEL_FILE = (
    WORKSPACE_DIR
    / "01自组织映射分析"
    / "后续APCS-MLR输入数据"
    / "SOM_k3_样本标签.csv"
)
BASE_155_FILE = PROJECT_DIR / "输入文件" / "Light-data-155.csv"
SPLIT_155_FILE = OUTPUT_DIR / "中间数据" / "建模数据_F1_五源严格版_155.csv"
SOM_FIELDS = [
    "Sample_ID",
    "SOM_cluster",
    "BMU_node",
    "BMU_row",
    "BMU_col",
    "BMU_x",
    "BMU_y",
    "BMU_distance",
    "second_BMU_node",
]

RECEPTOR_METALS = {"As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"}
CORE_FEATURES = [
    "PH",
    "D_Mine",
    "D_Plant",
    "D_Road",
    "Elevation",
    "Fe_Index",
    "NDVI",
    "Slope",
    "clay_pct",
    "soc_g_kg",
]

SOURCE_DEFINITIONS = {
    "F1": {
        "source_name": "工矿-交通 Cd-Zn 源",
        "expected": [("D_Road", -1), ("D_Mine", -1), ("D_Plant", -1)],
    },
    "F2": {
        "source_name": "Hg-As 沉降/农业复合源",
        "expected": [("NDVI", -1), ("D_Mine", -1), ("D_Plant", -1)],
    },
    "F3": {
        "source_name": "成土母质自然源",
        "expected": [("D_Mine", 1), ("D_Plant", 1)],
    },
    "F4": {
        "source_name": "Cr-Cu 母质-工业混合源",
        "expected": [("GEE_DW_fraction_built", 1), ("FE_cec_x_clay", 1)],
    },
    "F5": {
        "source_name": "Pb 交通沉降源",
        "expected": [("D_Road", -1), ("FE_inverse1p_D_Road", 1)],
    },
}

SOURCE_SUPPLEMENTARY_NUMERIC = {
    "F1": [
        "cec_cmol_kg_0_20cm",
        "GEE_DW_fraction_bare",
        "GEE_DW_fraction_built",
        "GEE_DW_fraction_crops",
        "GEE_S2_NDBI_mean",
        "GEE_S2_BSI_mean",
        "GEE_S2_NDVI_mean",
        "GEE_S2_NDVI_std",
        "GEE_VIIRS_avg_rad_mean",
        "GEE_ERA5_precip_mm_per_year",
        "GEE_ERA5_surface_runoff_mm_per_year",
        "GEE_ERA5_subsurface_runoff_mm_per_year",
        "FE_inverse1p_D_Road",
        "FE_inverse1p_D_Mine",
        "FE_inverse1p_D_Plant",
    ],
    "F2": [
        "cec_cmol_kg_0_20cm",
        "GEE_DW_fraction_bare",
        "GEE_DW_fraction_built",
        "GEE_DW_fraction_crops",
        "GEE_S2_NDVI_mean",
        "GEE_S2_NDVI_p10",
        "GEE_S2_NDVI_p90",
        "GEE_S2_NDVI_std",
        "GEE_S2_BSI_mean",
        "GEE_ERA5_precip_mm_per_year",
        "GEE_ERA5_soil_water_layer1",
        "GEE_ERA5_soil_water_layer2",
        "GEE_ERA5_surface_runoff_mm_per_year",
        "GEE_ERA5_potential_evaporation_mm_per_year",
        "GEE_VIIRS_avg_rad_mean",
    ],
    "F3": [
        "cec_cmol_kg_0_20cm",
        "GEE_DW_fraction_bare",
        "GEE_DW_fraction_grass",
        "GEE_DW_fraction_shrub_and_scrub",
        "GEE_S2_NDVI_mean",
        "GEE_S2_NDVI_std",
        "GEE_ERA5_soil_water_layer1",
        "GEE_ERA5_soil_water_layer2",
        "GEE_ERA5_precip_mm_per_year",
        "GEE_ERA5_temperature_C",
        "GEE_SRTM_aspect",
        "GEE_SRTM_hillshade",
        "FE_cec_x_clay",
        "FE_cec_x_soc",
    ],
    "F4": [
        "cec_cmol_kg_0_20cm",
        "GEE_DW_fraction_bare",
        "GEE_DW_fraction_built",
        "GEE_S2_NDBI_mean",
        "GEE_S2_NDBI_p90",
        "GEE_S2_BSI_mean",
        "GEE_VIIRS_avg_rad_mean",
        "GEE_ERA5_soil_water_layer1",
        "GEE_ERA5_soil_water_layer2",
        "GEE_ERA5_precip_mm_per_year",
        "FE_cec_x_clay",
        "FE_cec_x_soc",
        "FE_nightlight_x_ndbi",
    ],
    "F5": [
        "cec_cmol_kg_0_20cm",
        "GEE_DW_fraction_bare",
        "GEE_DW_fraction_built",
        "GEE_S2_NDBI_mean",
        "GEE_S2_BSI_mean",
        "GEE_S2_NDVI_std",
        "GEE_VIIRS_avg_rad_mean",
        "GEE_ERA5_precip_mm_per_year",
        "GEE_ERA5_surface_runoff_mm_per_year",
        "GEE_ERA5_subsurface_runoff_mm_per_year",
        "FE_inverse1p_D_Road",
        "FE_log1p_D_Road",
        "FE_nightlight_x_ndbi",
    ],
}

SOURCE_CATEGORICAL = {
    "F1": ["DW_class_en", "geology_unit"],
    "F2": ["DW_class_en", "soil_type_inferred_cn"],
    "F3": ["soil_type_inferred_cn", "geology_unit"],
    "F4": ["soil_type_inferred_cn", "geology_unit", "DW_class_en"],
    "F5": ["DW_class_en", "geology_unit"],
}


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    objective: str
    max_depth: int
    num_leaves: int
    target_scale: str
    selector_mode: str


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_som_partition(data: pd.DataFrame):
    if not SOM_LABEL_FILE.exists():
        raise FileNotFoundError(SOM_LABEL_FILE)
    som = pd.read_csv(SOM_LABEL_FILE, encoding="utf-8-sig")
    missing = [field for field in SOM_FIELDS if field not in som.columns]
    if missing:
        raise KeyError(f"SOM sample table is missing fields: {missing}")
    if som["Sample_ID"].duplicated().any():
        duplicates = som.loc[som["Sample_ID"].duplicated(), "Sample_ID"].tolist()
        raise ValueError(f"Duplicate SOM Sample_ID values: {duplicates[:10]}")

    base_ids = set(data["Sample_ID"].astype(str))
    som_ids = set(som["Sample_ID"].astype(str))
    missing_ids = sorted(base_ids - som_ids)
    if missing_ids:
        raise ValueError(f"SOM labels missing target samples: {missing_ids[:10]}")

    merged = data.merge(som[SOM_FIELDS], on="Sample_ID", how="left", validate="one_to_one")
    if merged["SOM_cluster"].isna().any():
        raise ValueError("SOM merge produced missing cluster labels")
    merged["SOM_cluster"] = merged["SOM_cluster"].astype(int)

    all_counts = som.groupby("SOM_cluster").size().rename("all_SOM_sample_count")
    analyzed_counts = merged.groupby("SOM_cluster").size().rename("APCS_target_sample_count")
    coverage = pd.concat([all_counts, analyzed_counts], axis=1).fillna(0).reset_index()
    coverage["all_SOM_sample_count"] = coverage["all_SOM_sample_count"].astype(int)
    coverage["APCS_target_sample_count"] = coverage["APCS_target_sample_count"].astype(int)
    coverage["excluded_before_LightGBM_count"] = (
        coverage["all_SOM_sample_count"] - coverage["APCS_target_sample_count"]
    )
    coverage["APCS_target_coverage_pct"] = (
        100.0 * coverage["APCS_target_sample_count"] / coverage["all_SOM_sample_count"]
    )
    coverage["mechanism_analysis_available"] = coverage["APCS_target_sample_count"].gt(0)

    audit = pd.DataFrame(
        [
            {
                "required_field_family": "SOM_cluster/BMU",
                "available": True,
                "source_file": str(SOM_LABEL_FILE),
                "SOM_source_rows": len(som),
                "APCS_target_rows": len(data),
                "matched_target_rows": len(merged),
                "missing_target_rows": len(missing_ids),
                "extra_SOM_rows_without_APCS_target": len(som_ids - base_ids),
                "sample_level_SOM_partition_used": True,
                "SOM_used_as_predictor": False,
                "SOM_use": "post-hoc stratification of source contributions and OOF SHAP only",
                "impact": "cluster-specific mechanisms are estimable only where APCS targets exist",
            }
        ]
    )
    return merged, audit, coverage


def safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    finite = np.isfinite(first) & np.isfinite(second)
    first = first[finite]
    second = second[finite]
    if len(first) < 3 or np.ptp(first) <= 1e-12 or np.ptp(second) <= 1e-12:
        return np.nan
    return float(spearmanr(first, second).statistic)


def transform_target(y: np.ndarray, scale: str) -> np.ndarray:
    return np.log1p(y) if scale == "log1p" else y


def inverse_target(y: np.ndarray, scale: str) -> np.ndarray:
    if scale == "log1p":
        return np.clip(np.expm1(y), 0.0, None)
    return np.clip(y, 0.0, None)


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    rmse = float(math.sqrt(mean_squared_error(truth, prediction)))
    mae = float(mean_absolute_error(truth, prediction))
    mean_value = float(np.mean(truth))
    return {
        "R2": float(r2_score(truth, prediction)),
        "RMSE": rmse,
        "RMSE_to_mean": rmse / mean_value,
        "MAE": mae,
        "MAE_to_mean": mae / mean_value,
    }


def candidate_specs() -> list[CandidateSpec]:
    rows = []
    model_configs = [
        ("regression_d2", "regression", 2, 4),
        ("huber_d2", "huber", 2, 4),
        ("huber_mid_d2", "huber", 2, 4),
        ("l1_d2", "regression_l1", 2, 4),
        ("regression_d3", "regression", 3, 7),
        ("huber_d3", "huber", 3, 7),
        ("l1_d3", "regression_l1", 3, 7),
        ("regression_d4", "regression", 4, 15),
    ]
    for model_name, objective, depth, leaves in model_configs:
        for target_scale in ["raw", "log1p"]:
            for selector_mode in ["core_plus_5", "core_plus_10", "all"]:
                rows.append(
                    CandidateSpec(
                        name=f"{model_name}_{target_scale}_{selector_mode}",
                        objective=objective,
                        max_depth=depth,
                        num_leaves=leaves,
                        target_scale=target_scale,
                        selector_mode=selector_mode,
                    )
                )
    return rows


def build_pipeline(
    integration: Any,
    numeric: list[str],
    categorical: list[str],
    spec: CandidateSpec,
) -> Pipeline:
    preprocessor = integration.make_preprocessor(numeric, categorical)
    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if spec.selector_mode != "all":
        extra_count = 5 if spec.selector_mode == "core_plus_5" else 10
        mandatory_indices = tuple(numeric.index(name) for name in CORE_FEATURES)
        steps.append(
            (
                "selector",
                MandatoryPlusSelectKBest(
                    mandatory_indices=mandatory_indices,
                    extra_feature_count=extra_count,
                ),
            )
        )
    is_mid_regularized = spec.name.startswith("huber_mid_d2")
    steps.append(
        (
            "model",
            LGBMRegressor(
                objective=spec.objective,
                n_estimators=900,
                learning_rate=0.02,
                max_depth=spec.max_depth,
                num_leaves=spec.num_leaves,
                min_child_samples=5 if is_mid_regularized else 3,
                reg_alpha=0.20 if is_mid_regularized else 0.05,
                reg_lambda=1.5 if is_mid_regularized else 0.5,
                feature_fraction=0.85 if is_mid_regularized else 0.90,
                bagging_fraction=0.90 if is_mid_regularized else 0.95,
                bagging_freq=1,
                random_state=RANDOM_STATE,
                verbosity=-1,
                n_jobs=1,
            ),
        )
    )
    return Pipeline(steps)


def source_features(data: pd.DataFrame, short: str) -> tuple[list[str], list[str]]:
    numeric = CORE_FEATURES + [
        feature
        for feature in SOURCE_SUPPLEMENTARY_NUMERIC[short]
        if feature in data.columns and feature not in CORE_FEATURES
    ]
    categorical = [feature for feature in SOURCE_CATEGORICAL[short] if feature in data.columns]
    if len(numeric) != len(set(numeric)):
        raise ValueError(f"Duplicate numeric features for {short}")
    forbidden = (set(numeric) | set(categorical)) & RECEPTOR_METALS
    if forbidden:
        raise ValueError(f"Receptor metals entered mechanism features: {sorted(forbidden)}")
    return numeric, categorical


def transformed_matrix_and_names(fitted: Pipeline, X: pd.DataFrame):
    preprocessor = fitted.named_steps["preprocessor"]
    values = np.asarray(preprocessor.transform(X), dtype=float)
    names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
    if "selector" in fitted.named_steps:
        selector = fitted.named_steps["selector"]
        values = np.asarray(selector.transform(values), dtype=float)
        names = names[selector.get_support()]
    return values, names


def select_on_development(
    integration: Any,
    data: pd.DataFrame,
    split: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, CandidateSpec]]:
    development_index = split.index[split["split"].isin(["train", "validation"])].to_numpy()
    groups = split.loc[development_index, "spatial_group"].astype(str).to_numpy()
    folds = list(GroupKFold(CV_SPLITS).split(development_index, groups=groups))
    detail_rows = []
    selected_specs: dict[str, CandidateSpec] = {}

    for target, short in integration.TARGETS:
        numeric, categorical = source_features(data, short)
        X = data[numeric + categorical]
        y = data[target].to_numpy(dtype=float)
        y_development = y[development_index]
        for spec in candidate_specs():
            prediction = np.full(len(development_index), np.nan, dtype=float)
            for train_relative, validation_relative in folds:
                train_index = development_index[train_relative]
                validation_index = development_index[validation_relative]
                fitted = build_pipeline(integration, numeric, categorical, spec).fit(
                    X.iloc[train_index],
                    transform_target(y[train_index], spec.target_scale),
                )
                prediction[validation_relative] = inverse_target(
                    np.asarray(fitted.predict(X.iloc[validation_index])).ravel(),
                    spec.target_scale,
                )
            result = metrics(y_development, prediction)
            development_fit = build_pipeline(integration, numeric, categorical, spec).fit(
                X.iloc[development_index],
                transform_target(y_development, spec.target_scale),
            )
            development_fitted = inverse_target(
                np.asarray(development_fit.predict(X.iloc[development_index])).ravel(),
                spec.target_scale,
            )
            development_train_r2 = r2_score(y_development, development_fitted)
            detail_rows.append(
                {
                    "target": target,
                    "target_short": short,
                    "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                    "candidate": spec.name,
                    "objective": spec.objective,
                    "target_scale": spec.target_scale,
                    "selector_mode": spec.selector_mode,
                    "numeric_feature_pool_count": len(numeric),
                    "categorical_feature_pool_count": len(categorical),
                    "development_spatial_cv_R2": result["R2"],
                    "development_train_R2": development_train_r2,
                    "development_spatial_cv_RMSE_to_mean": result["RMSE_to_mean"],
                    "development_spatial_cv_MAE_to_mean": result["MAE_to_mean"],
                    "test_target_used_for_selection": False,
                    "receptor_metal_predictor_count": 0,
                    "parent_metal_offset_used": False,
                }
            )

    detail = pd.DataFrame(detail_rows)
    selected_rows = []
    specs = {spec.name: spec for spec in candidate_specs()}
    for short, group in detail.groupby("target_short", sort=True):
        if short == "F1":
            eligible = group.loc[group["development_train_R2"].between(0.80, 0.90, inclusive="both")]
        else:
            eligible = group.loc[group["development_train_R2"] >= 0.40]
        selection_pool = eligible if not eligible.empty else group
        row = selection_pool.sort_values(
            ["development_spatial_cv_R2", "development_spatial_cv_RMSE_to_mean"],
            ascending=[False, True],
        ).iloc[0]
        selected_rows.append(row)
        selected_specs[short] = specs[str(row["candidate"])]
    return detail, pd.DataFrame(selected_rows).reset_index(drop=True), selected_specs


def evaluate_fixed_test(
    integration: Any,
    data: pd.DataFrame,
    split: pd.DataFrame,
    selected_specs: dict[str, CandidateSpec],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    development_index = split.index[split["split"].isin(["train", "validation"])].to_numpy()
    test_index = split.index[split["split"].eq("test")].to_numpy()
    rows = []
    prediction_rows = []
    for target, short in integration.TARGETS:
        numeric, categorical = source_features(data, short)
        X = data[numeric + categorical]
        y = data[target].to_numpy(dtype=float)
        spec = selected_specs[short]
        fitted = build_pipeline(integration, numeric, categorical, spec).fit(
            X.iloc[development_index],
            transform_target(y[development_index], spec.target_scale),
        )
        all_prediction = inverse_target(
            np.asarray(fitted.predict(X)).ravel(),
            spec.target_scale,
        )
        train_result = metrics(y[development_index], all_prediction[development_index])
        test_result = metrics(y[test_index], all_prediction[test_index])
        rows.append(
            {
                "target": target,
                "target_short": short,
                "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                "selected_candidate": spec.name,
                "train_R2": train_result["R2"],
                "test_R2": test_result["R2"],
                "train_test_R2_gap": train_result["R2"] - test_result["R2"],
                "test_RMSE_to_mean": test_result["RMSE_to_mean"],
                "test_MAE_to_mean": test_result["MAE_to_mean"],
                "interpretation_guardrail": (
                    "positive_test_signal"
                    if test_result["R2"] > 0
                    else "no_positive_test_signal_exploratory_only"
                ),
                "parent_metal_offset_used": False,
                "receptor_metal_predictor_count": 0,
            }
        )
        prediction_rows.append(
            pd.DataFrame(
                {
                    "target_short": short,
                    "Sample_ID": data["Sample_ID"].astype(str),
                    "SOM_cluster": data["SOM_cluster"].astype(int),
                    "BMU_node": data["BMU_node"].astype(int),
                    "split": split["split"].astype(str),
                    "spatial_group": split["spatial_group"].astype(str),
                    "observed": y,
                    "predicted": all_prediction,
                    "residual": y - all_prediction,
                }
            )
        )
        joblib.dump(
            {
                "model": fitted,
                "target": target,
                "target_short": short,
                "numeric_features": numeric,
                "categorical_features": categorical,
                "target_scale": spec.target_scale,
                "analysis_scope": "strict external-driver association model",
                "parent_metal_offset_used": False,
                "receptor_metals_used": False,
            },
            MODEL_DIR / f"Mechanism_first_LightGBM_{short}.joblib",
        )
    return pd.DataFrame(rows), pd.concat(prediction_rows, ignore_index=True)


def cross_fitted_shap(
    integration: Any,
    data: pd.DataFrame,
    split: pd.DataFrame,
    selected_specs: dict[str, CandidateSpec],
):
    groups = split["spatial_group"].astype(str).to_numpy()
    folds = list(GroupKFold(CV_SPLITS).split(np.arange(len(data)), groups=groups))
    prediction_rows = []
    shap_rows = []
    fold_importance_rows = []
    interaction_rows = []

    for target, short in integration.TARGETS:
        numeric, categorical = source_features(data, short)
        X = data[numeric + categorical]
        y = data[target].to_numpy(dtype=float)
        spec = selected_specs[short]
        for fold_number, (train_index, validation_index) in enumerate(folds, start=1):
            fitted = build_pipeline(integration, numeric, categorical, spec).fit(
                X.iloc[train_index],
                transform_target(y[train_index], spec.target_scale),
            )
            prediction = inverse_target(
                np.asarray(fitted.predict(X.iloc[validation_index])).ravel(),
                spec.target_scale,
            )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "target_short": short,
                        "Sample_ID": data.iloc[validation_index]["Sample_ID"].astype(str).to_numpy(),
                        "SOM_cluster": data.iloc[validation_index]["SOM_cluster"].astype(int).to_numpy(),
                        "BMU_node": data.iloc[validation_index]["BMU_node"].astype(int).to_numpy(),
                        "outer_fold": fold_number,
                        "observed": y[validation_index],
                        "predicted": prediction,
                        "residual": y[validation_index] - prediction,
                    }
                )
            )

            transformed, feature_names = transformed_matrix_and_names(
                fitted,
                X.iloc[validation_index],
            )
            model = fitted.named_steps["model"]
            explainer = shap.TreeExplainer(model)
            values = np.squeeze(np.asarray(explainer.shap_values(transformed), dtype=float))
            if values.ndim != 2:
                raise ValueError(f"Unexpected SHAP shape for {short}: {values.shape}")
            fold_importance = np.mean(np.abs(values), axis=0)
            fold_rank = pd.Series(fold_importance).rank(method="min", ascending=False).to_numpy()
            for feature_index, feature in enumerate(feature_names):
                fold_importance_rows.append(
                    {
                        "target_short": short,
                        "outer_fold": fold_number,
                        "feature": str(feature),
                        "mean_abs_SHAP": float(fold_importance[feature_index]),
                        "rank_in_fold": int(fold_rank[feature_index]),
                        "top10_in_fold": bool(fold_rank[feature_index] <= TOP_FEATURE_COUNT),
                    }
                )
                for local_row, sample_index in enumerate(validation_index):
                    shap_rows.append(
                        {
                            "target_short": short,
                            "Sample_ID": str(data.iloc[sample_index]["Sample_ID"]),
                            "SOM_cluster": int(data.iloc[sample_index]["SOM_cluster"]),
                            "BMU_node": int(data.iloc[sample_index]["BMU_node"]),
                            "outer_fold": fold_number,
                            "feature": str(feature),
                            "transformed_feature_value": float(transformed[local_row, feature_index]),
                            "SHAP_value": float(values[local_row, feature_index]),
                            "target_scale": spec.target_scale,
                        }
                    )

            try:
                interactions = np.squeeze(
                    np.asarray(explainer.shap_interaction_values(transformed), dtype=float)
                )
                if interactions.ndim == 3:
                    mean_interaction = np.mean(np.abs(interactions), axis=0)
                    for left in range(len(feature_names)):
                        for right in range(left + 1, len(feature_names)):
                            interaction_rows.append(
                                {
                                    "target_short": short,
                                    "outer_fold": fold_number,
                                    "feature_1": str(feature_names[left]),
                                    "feature_2": str(feature_names[right]),
                                    "mean_abs_SHAP_interaction": float(
                                        mean_interaction[left, right]
                                    ),
                                }
                            )
            except Exception:
                pass

    return (
        pd.concat(prediction_rows, ignore_index=True),
        pd.DataFrame(shap_rows),
        pd.DataFrame(fold_importance_rows),
        pd.DataFrame(interaction_rows),
    )


def summarize_oof(
    data: pd.DataFrame,
    oof_prediction: pd.DataFrame,
    shap_long: pd.DataFrame,
    fold_importance: pd.DataFrame,
    interactions: pd.DataFrame,
):
    oof_metric_rows = []
    for short, group in oof_prediction.groupby("target_short", sort=True):
        result = metrics(group["observed"].to_numpy(), group["predicted"].to_numpy())
        oof_metric_rows.append(
            {
                "target_short": short,
                "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                "full_spatial_oof_R2": result["R2"],
                "full_spatial_oof_RMSE_to_mean": result["RMSE_to_mean"],
                "full_spatial_oof_MAE_to_mean": result["MAE_to_mean"],
                "prediction_purpose": "interpretation_guardrail_not_mapping_claim",
            }
        )
    oof_metrics = pd.DataFrame(oof_metric_rows)

    sample_ids = data["Sample_ID"].astype(str).tolist()
    global_rows = []
    direction_rows = []
    threshold_rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    for short, source_shap in shap_long.groupby("target_short", sort=True):
        features = sorted(source_shap["feature"].unique())
        pivot = source_shap.pivot_table(
            index="Sample_ID",
            columns="feature",
            values="SHAP_value",
            aggfunc="first",
        ).reindex(index=sample_ids, columns=features, fill_value=0.0).fillna(0.0)
        absolute = np.abs(pivot.to_numpy(dtype=float))
        bootstrap_indices = rng.integers(0, len(pivot), size=(BOOTSTRAP_REPEATS, len(pivot)))
        bootstrap_means = absolute[bootstrap_indices, :].mean(axis=1)
        source_fold = fold_importance[fold_importance["target_short"].eq(short)]
        for feature_index, feature in enumerate(features):
            fold_feature = source_fold[source_fold["feature"].eq(feature)]
            global_rows.append(
                {
                    "target_short": short,
                    "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                    "feature": feature,
                    "mean_abs_OOF_SHAP": float(absolute[:, feature_index].mean()),
                    "bootstrap_CI025": float(
                        np.quantile(bootstrap_means[:, feature_index], 0.025)
                    ),
                    "bootstrap_CI975": float(
                        np.quantile(bootstrap_means[:, feature_index], 0.975)
                    ),
                    "selected_fold_fraction": float(
                        fold_feature["outer_fold"].nunique() / CV_SPLITS
                    ),
                    "top10_fold_fraction": float(
                        fold_feature["top10_in_fold"].astype(bool).sum() / CV_SPLITS
                    ),
                }
            )
            selected_rows = source_shap[source_shap["feature"].eq(feature)]
            pooled_direction = safe_spearman(
                selected_rows["transformed_feature_value"].to_numpy(),
                selected_rows["SHAP_value"].to_numpy(),
            )
            fold_directions = []
            for _, fold_group in selected_rows.groupby("outer_fold"):
                fold_directions.append(
                    safe_spearman(
                        fold_group["transformed_feature_value"].to_numpy(),
                        fold_group["SHAP_value"].to_numpy(),
                    )
                )
            finite_directions = np.asarray(
                [value for value in fold_directions if np.isfinite(value)], dtype=float
            )
            if len(finite_directions) and np.isfinite(pooled_direction):
                sign_consistency = float(
                    np.mean(np.sign(finite_directions) == np.sign(pooled_direction))
                )
            else:
                sign_consistency = np.nan
            direction_rows.append(
                {
                    "target_short": short,
                    "feature": feature,
                    "pooled_feature_SHAP_spearman": pooled_direction,
                    "finite_fold_direction_count": len(finite_directions),
                    "fold_sign_consistency": sign_consistency,
                    "direction_stable": bool(
                        np.isfinite(pooled_direction)
                        and abs(pooled_direction) >= 0.10
                        and np.isfinite(sign_consistency)
                        and sign_consistency >= 0.60
                    ),
                }
            )

        top_features = (
            pd.DataFrame(global_rows)
            .query("target_short == @short")
            .nlargest(TOP_FEATURE_COUNT, "mean_abs_OOF_SHAP")["feature"]
            .tolist()
        )
        target_lookup = source_shap.pivot_table(
            index="Sample_ID", columns="feature", values="SHAP_value", aggfunc="first"
        )
        for feature in top_features:
            if feature not in data.columns:
                continue
            values = data.set_index(data["Sample_ID"].astype(str))[feature].reindex(sample_ids)
            shap_values = target_lookup.get(feature, pd.Series(index=sample_ids, dtype=float)).reindex(
                sample_ids
            ).fillna(0.0)
            try:
                bins = pd.qcut(values, q=min(5, values.nunique()), duplicates="drop")
            except Exception:
                continue
            binned = pd.DataFrame({"value": values, "shap": shap_values, "bin": bins}).dropna()
            for bin_label, bin_group in binned.groupby("bin", observed=True):
                threshold_rows.append(
                    {
                        "target_short": short,
                        "feature": feature,
                        "bin": str(bin_label),
                        "n": len(bin_group),
                        "median_feature_value": float(bin_group["value"].median()),
                        "mean_OOF_SHAP": float(bin_group["shap"].mean()),
                    }
                )

    global_importance = pd.DataFrame(global_rows)
    global_importance["global_rank"] = global_importance.groupby("target_short")[
        "mean_abs_OOF_SHAP"
    ].rank(method="min", ascending=False)
    direction = pd.DataFrame(direction_rows)
    thresholds = pd.DataFrame(threshold_rows)
    if interactions.empty:
        interaction_summary = interactions
    else:
        interaction_summary = (
            interactions.groupby(["target_short", "feature_1", "feature_2"], as_index=False)[
                "mean_abs_SHAP_interaction"
            ]
            .mean()
            .sort_values(["target_short", "mean_abs_SHAP_interaction"], ascending=[True, False])
        )
        interaction_summary["interaction_rank"] = interaction_summary.groupby("target_short")[
            "mean_abs_SHAP_interaction"
        ].rank(method="min", ascending=False)
    return oof_metrics, global_importance, direction, thresholds, interaction_summary


def benjamini_hochberg(values: pd.Series) -> np.ndarray:
    raw = values.to_numpy(dtype=float)
    order = np.argsort(raw)
    ranked = raw[order]
    adjusted = np.empty(len(raw), dtype=float)
    running = 1.0
    for position in range(len(raw) - 1, -1, -1):
        rank = position + 1
        running = min(running, ranked[position] * len(raw) / rank)
        adjusted[order[position]] = min(running, 1.0)
    return adjusted


def summarize_threshold_candidates(
    thresholds: pd.DataFrame,
    global_importance: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    top_rank = global_importance[global_importance["global_rank"].le(5)][
        ["target_short", "feature", "global_rank"]
    ]
    for (short, feature), group in thresholds.merge(
        top_rank, on=["target_short", "feature"], how="inner"
    ).groupby(["target_short", "feature"], sort=True):
        group = group.sort_values("median_feature_value")
        x = group["median_feature_value"].to_numpy(dtype=float)
        y = group["mean_OOF_SHAP"].to_numpy(dtype=float)
        crossings = []
        for index in range(len(group) - 1):
            left_y, right_y = y[index], y[index + 1]
            if left_y == 0:
                crossings.append(float(x[index]))
            elif left_y * right_y < 0:
                fraction = abs(left_y) / (abs(left_y) + abs(right_y))
                crossings.append(float(x[index] + fraction * (x[index + 1] - x[index])))
        response_rho = safe_spearman(x, y)
        if np.isfinite(response_rho) and response_rho >= 0.60:
            trend = "mostly_increasing"
        elif np.isfinite(response_rho) and response_rho <= -0.60:
            trend = "mostly_decreasing"
        else:
            trend = "non_monotonic_or_weak"
        rows.append(
            {
                "target_short": short,
                "feature": feature,
                "global_rank": int(group["global_rank"].iloc[0]),
                "response_bin_count": len(group),
                "binned_response_spearman": response_rho,
                "response_pattern": trend,
                "zero_crossing_count": len(crossings),
                "zero_crossing_candidates": "; ".join(f"{value:.6g}" for value in crossings),
                "candidate_is_descriptive_not_causal_threshold": True,
            }
        )
    return pd.DataFrame(rows)


def summarize_som_mechanisms(
    integration: Any,
    data: pd.DataFrame,
    shap_long: pd.DataFrame,
    global_importance: pd.DataFrame,
):
    contribution_rows = []
    test_rows = []
    clusters = sorted(data["SOM_cluster"].dropna().astype(int).unique())
    for target, short in integration.TARGETS:
        for cluster, group in data.groupby("SOM_cluster", sort=True):
            values = group[target].to_numpy(dtype=float)
            contribution_rows.append(
                {
                    "target_short": short,
                    "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                    "SOM_cluster": int(cluster),
                    "n": len(values),
                    "mean_source_concentration": float(np.mean(values)),
                    "median_source_concentration": float(np.median(values)),
                    "sd_source_concentration": float(np.std(values, ddof=1)),
                }
            )
        grouped_values = [
            data.loc[data["SOM_cluster"].eq(cluster), target].to_numpy(dtype=float)
            for cluster in clusters
        ]
        statistic, p_value = kruskal(*grouped_values)
        epsilon_squared = max(
            0.0,
            (float(statistic) - len(clusters) + 1) / (len(data) - len(clusters)),
        )
        test_rows.append(
            {
                "target_short": short,
                "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                "test_type": "kruskal_wallis_all_clusters",
                "cluster_1": np.nan,
                "cluster_2": np.nan,
                "cluster_1_n": np.nan,
                "cluster_2_n": np.nan,
                "test_statistic": float(statistic),
                "p_value": float(p_value),
                "rank_biserial_cluster1_minus_cluster2": np.nan,
                "epsilon_squared": epsilon_squared,
                "interpretation": "overall source-concentration difference among SOM clusters",
            }
        )
        for first_cluster, second_cluster in combinations(clusters, 2):
            first = data.loc[
                data["SOM_cluster"].eq(first_cluster), target
            ].to_numpy(dtype=float)
            second = data.loc[
                data["SOM_cluster"].eq(second_cluster), target
            ].to_numpy(dtype=float)
            pair_statistic, pair_p = mannwhitneyu(first, second, alternative="two-sided")
            rank_biserial = 2.0 * float(pair_statistic) / (len(first) * len(second)) - 1.0
            test_rows.append(
                {
                    "target_short": short,
                    "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                    "test_type": "mann_whitney_pairwise",
                    "cluster_1": first_cluster,
                    "cluster_2": second_cluster,
                    "cluster_1_n": len(first),
                    "cluster_2_n": len(second),
                    "test_statistic": float(pair_statistic),
                    "p_value": float(pair_p),
                    "rank_biserial_cluster1_minus_cluster2": rank_biserial,
                    "epsilon_squared": np.nan,
                    "interpretation": "positive rank-biserial means larger values in cluster_1",
                }
            )

    contribution_summary = pd.DataFrame(contribution_rows)
    contribution_tests = pd.DataFrame(test_rows)
    if not contribution_tests.empty:
        contribution_tests["BH_FDR_q"] = contribution_tests.groupby("test_type")[
            "p_value"
        ].transform(lambda values: benjamini_hochberg(values))

    cluster_rows = []
    contrast_rows = []
    sample_cluster = data.set_index(data["Sample_ID"].astype(str))["SOM_cluster"].astype(int)
    for short, source_importance in global_importance.groupby("target_short", sort=True):
        features = sorted(source_importance["feature"].unique())
        source_shap = shap_long[shap_long["target_short"].eq(short)]
        pivot = source_shap.pivot_table(
            index="Sample_ID", columns="feature", values="SHAP_value", aggfunc="first"
        ).reindex(index=sample_cluster.index, columns=features, fill_value=0.0).fillna(0.0)
        for cluster in clusters:
            cluster_ids = sample_cluster.index[sample_cluster.eq(cluster)]
            cluster_values = pivot.loc[cluster_ids]
            for feature in features:
                selected = source_shap[
                    source_shap["feature"].eq(feature)
                    & source_shap["Sample_ID"].isin(cluster_ids)
                ]
                direction_rho = safe_spearman(
                    selected["transformed_feature_value"].to_numpy(dtype=float),
                    selected["SHAP_value"].to_numpy(dtype=float),
                )
                values = cluster_values[feature].to_numpy(dtype=float)
                cluster_rows.append(
                    {
                        "target_short": short,
                        "source_name": SOURCE_DEFINITIONS[short]["source_name"],
                        "SOM_cluster": int(cluster),
                        "feature": feature,
                        "n_samples": len(cluster_ids),
                        "n_with_feature_selected": int(selected["Sample_ID"].nunique()),
                        "mean_abs_OOF_SHAP": float(np.mean(np.abs(values))),
                        "mean_OOF_SHAP": float(np.mean(values)),
                        "within_cluster_feature_SHAP_spearman": direction_rho,
                    }
                )

        for first_cluster, second_cluster in combinations(clusters, 2):
            first_ids = sample_cluster.index[sample_cluster.eq(first_cluster)]
            second_ids = sample_cluster.index[sample_cluster.eq(second_cluster)]
            for feature in features:
                first = np.abs(pivot.loc[first_ids, feature].to_numpy(dtype=float))
                second = np.abs(pivot.loc[second_ids, feature].to_numpy(dtype=float))
                statistic, p_value = mannwhitneyu(first, second, alternative="two-sided")
                contrast_rows.append(
                    {
                        "target_short": short,
                        "feature": feature,
                        "cluster_1": first_cluster,
                        "cluster_2": second_cluster,
                        "cluster_1_mean_abs_SHAP": float(np.mean(first)),
                        "cluster_2_mean_abs_SHAP": float(np.mean(second)),
                        "cluster1_minus_cluster2_mean_abs_SHAP": float(
                            np.mean(first) - np.mean(second)
                        ),
                        "mann_whitney_U": float(statistic),
                        "p_value": float(p_value),
                    }
                )

    cluster_shap = pd.DataFrame(cluster_rows)
    cluster_shap["rank_within_source_and_cluster"] = cluster_shap.groupby(
        ["target_short", "SOM_cluster"]
    )["mean_abs_OOF_SHAP"].rank(method="min", ascending=False)
    contrasts = pd.DataFrame(contrast_rows)
    if not contrasts.empty:
        contrasts["BH_FDR_q_within_source"] = contrasts.groupby("target_short")[
            "p_value"
        ].transform(lambda values: benjamini_hochberg(values))
        contrasts = contrasts.sort_values(
            ["target_short", "BH_FDR_q_within_source", "p_value"]
        )
    return contribution_summary, contribution_tests, cluster_shap, contrasts


def physical_review(
    fixed_test: pd.DataFrame,
    selected: pd.DataFrame,
    oof_metrics: pd.DataFrame,
    global_importance: pd.DataFrame,
    direction: pd.DataFrame,
):
    evidence = global_importance.merge(direction, on=["target_short", "feature"], how="left")
    rule_rows = []
    summary_rows = []
    for short, definition in SOURCE_DEFINITIONS.items():
        consistent = 0
        contradictory = 0
        for feature, expected_sign in definition["expected"]:
            row = evidence[
                (evidence["target_short"].eq(short)) & (evidence["feature"].eq(feature))
            ]
            if row.empty:
                status = "not_selected_in_any_fold"
                observed = np.nan
                stable = False
                rank = np.nan
            else:
                item = row.iloc[0]
                observed = float(item["pooled_feature_SHAP_spearman"])
                stable = bool(item["direction_stable"])
                rank = float(item["global_rank"])
                if stable and np.sign(observed) == expected_sign:
                    status = "consistent"
                    consistent += 1
                elif stable and np.sign(observed) != expected_sign:
                    status = "contradictory"
                    contradictory += 1
                else:
                    status = "weak_or_unstable"
            rule_rows.append(
                {
                    "target_short": short,
                    "source_name": definition["source_name"],
                    "feature": feature,
                    "expected_sign": "positive" if expected_sign > 0 else "negative",
                    "pooled_SHAP_direction": observed,
                    "direction_stable": stable,
                    "global_rank": rank,
                    "evidence_status": status,
                }
            )

        test_row = fixed_test[fixed_test["target_short"].eq(short)].iloc[0]
        selected_row = selected[selected["target_short"].eq(short)].iloc[0]
        oof_row = oof_metrics[oof_metrics["target_short"].eq(short)].iloc[0]
        top = evidence[evidence["target_short"].eq(short)].nlargest(
            TOP_FEATURE_COUNT, "mean_abs_OOF_SHAP"
        )
        stable_top_count = int(
            (
                top["direction_stable"].fillna(False).astype(bool)
                & top["top10_fold_fraction"].ge(0.60)
            ).sum()
        )
        signal_values = [
            float(selected_row["development_spatial_cv_R2"]),
            float(test_row["test_R2"]),
            float(oof_row["full_spatial_oof_R2"]),
        ]
        positive_signal_count = int(sum(value > 0 for value in signal_values))
        full_oof_nontrivial = float(oof_row["full_spatial_oof_R2"]) >= 0.05
        if positive_signal_count == 3 and full_oof_nontrivial:
            model_signal = "reproducible_nontrivial_positive_spatial_signal"
        elif positive_signal_count == 3:
            model_signal = "reproducible_but_trivial_positive_spatial_signal"
        elif positive_signal_count >= 1:
            model_signal = "split_dependent_positive_spatial_signal"
        else:
            model_signal = "no_positive_spatial_signal"

        if (
            positive_signal_count == 3
            and full_oof_nontrivial
            and contradictory == 0
            and stable_top_count >= 2
        ):
            grade = "moderate_mechanism_evidence"
        elif positive_signal_count >= 1 and consistent >= 1:
            grade = "exploratory_mechanism_evidence"
        else:
            grade = "insufficient_for_mechanism_claim"
        summary_rows.append(
            {
                "target_short": short,
                "source_name": definition["source_name"],
                "selected_candidate": selected_row["candidate"],
                "development_spatial_cv_R2": selected_row["development_spatial_cv_R2"],
                "fixed_test_R2": test_row["test_R2"],
                "full_spatial_oof_R2": oof_row["full_spatial_oof_R2"],
                "full_oof_R2_at_least_0_05": full_oof_nontrivial,
                "positive_spatial_evaluation_count": positive_signal_count,
                "model_signal_guardrail": model_signal,
                "expected_direction_consistent_count": consistent,
                "expected_direction_contradictory_count": contradictory,
                "stable_top10_driver_count": stable_top_count,
                "mechanism_evidence_grade": grade,
                "causal_claim_allowed": False,
                "recommended_wording": "潜在驱动因素/非线性关联机制",
            }
        )
    return pd.DataFrame(rule_rows), pd.DataFrame(summary_rows)


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        rendered = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.4f}")
            else:
                rendered.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def write_report(
    selected: pd.DataFrame,
    fixed_test: pd.DataFrame,
    oof_metrics: pd.DataFrame,
    global_importance: pd.DataFrame,
    direction: pd.DataFrame,
    interaction_summary: pd.DataFrame,
    threshold_candidates: pd.DataFrame,
    mechanism_summary: pd.DataFrame,
    som_coverage: pd.DataFrame,
    som_contribution_summary: pd.DataFrame,
    som_contribution_tests: pd.DataFrame,
    som_cluster_shap: pd.DataFrame,
    som_shap_contrasts: pd.DataFrame,
) -> Path:
    evidence = global_importance.merge(direction, on=["target_short", "feature"], how="left")
    top_rows = []
    for short, group in evidence.groupby("target_short", sort=True):
        rendered = []
        for _, row in group.nsmallest(5, "global_rank").iterrows():
            rho = row["pooled_feature_SHAP_spearman"]
            if not np.isfinite(rho) or abs(float(rho)) < 0.10:
                direction_label = "方向弱"
            else:
                direction_label = "正向" if float(rho) > 0 else "负向"
            rendered.append(
                f"{row['feature']}({direction_label}, 折稳定={row['top10_fold_fraction']:.0%})"
            )
        top_rows.append(
            {"target_short": short, "top5_OOF_SHAP_drivers": "; ".join(rendered)}
        )
    report_table = mechanism_summary.merge(pd.DataFrame(top_rows), on="target_short", how="left")

    contribution_pivot = som_contribution_summary.pivot(
        index=["target_short", "source_name"],
        columns="SOM_cluster",
        values="mean_source_concentration",
    ).reset_index()
    contribution_pivot.columns = [
        "target_short"
        if value == "target_short"
        else "source_name"
        if value == "source_name"
        else f"cluster_{int(value)}_mean"
        for value in contribution_pivot.columns
    ]
    overall_tests = som_contribution_tests[
        som_contribution_tests["test_type"].eq("kruskal_wallis_all_clusters")
    ][["target_short", "p_value", "BH_FDR_q", "epsilon_squared"]]
    contribution_table = contribution_pivot.merge(
        overall_tests,
        on="target_short",
        how="left",
    )
    significant_contrast_rows = []
    for short in sorted(SOURCE_DEFINITIONS):
        significant = som_shap_contrasts[
            som_shap_contrasts["target_short"].eq(short)
            & som_shap_contrasts["BH_FDR_q_within_source"].lt(0.05)
        ]
        significant_contrast_rows.append(
            {
                "target_short": short,
                "significant_driver_difference_count": len(significant),
                "significant_features": "; ".join(
                    f"C{int(row.cluster_1)}-C{int(row.cluster_2)}:{row.feature}"
                    for row in significant.itertuples()
                ),
            }
        )
    significant_contrast_table = pd.DataFrame(significant_contrast_rows)
    if int(som_coverage["APCS_target_sample_count"].sum()) == 155:
        reconstruction_note = (
            "本轮使用155点质量守恒扩展目标：五因子方向固定为原105点稳健模型，"
            "50个原缺失样点投影到同一APCS空间，并在155点上进行正系数稳健回归；"
            "样点来源份额归一到实测浓度减局地背景。新增贡献属于模型重建值，"
            "必须与直接源示踪观测区分。"
        )
    else:
        reconstruction_note = "本轮使用原APCS-MLR可用样点目标。"

    lines = [
        "# SOM + APCS-MLR + LightGBM + SHAP 机制优先分析报告",
        "",
        "## 分析定位",
        "",
        "本分析以驱动因子识别及来源机制解析为目标，不以未知区域高精度预测为目标。APCS-MLR样点级来源贡献作为因变量；ArcGIS距离、GEE、土地利用、地形、地质及土壤产品作为外部驱动变量。As/Cd/Cr/Cu/Hg/Ni/Pb/Zn均未进入模型，也未使用母体金属偏置量。",
        "",
        reconstruction_note,
        "",
        "LightGBM仍需学习来源贡献与环境变量的映射，因此空间CV和固定测试指标被保留为SHAP可信度边界。低R2不会被伪装成高精度，但也不作为唯一机制否决标准。",
        "",
        "## 机制证据汇总",
        "",
        markdown_table(
            report_table[
                [
                    "target_short",
                    "source_name",
                    "development_spatial_cv_R2",
                    "fixed_test_R2",
                    "full_spatial_oof_R2",
                    "full_oof_R2_at_least_0_05",
                    "positive_spatial_evaluation_count",
                    "expected_direction_consistent_count",
                    "expected_direction_contradictory_count",
                    "stable_top10_driver_count",
                    "mechanism_evidence_grade",
                    "top5_OOF_SHAP_drivers",
                ]
            ]
        ),
        "",
        "## 判读规则",
        "",
        "- `moderate_mechanism_evidence`：开发集空间CV、固定测试和全样点空间折外评估均为正信号，全样点折外R2至少为0.05，没有稳定反向的来源先验证据，并且至少两个Top10驱动在空间折间稳定。",
        "- `exploratory_mechanism_evidence`：三个空间评估中仅部分为正，但至少一个来源先验方向得到支持；只能写成探索性关联。",
        "- `insufficient_for_mechanism_claim`：缺少正空间信号或来源先验方向未被支持。",
        "- 所有结论均为观察性关联，不能直接写成严格因果效应。",
        "",
        "## SOM覆盖与边界",
        "",
        markdown_table(som_coverage),
        "",
        "SOM样点级`SOM_cluster/BMU`已按`Sample_ID`一对一合并，仅用于分层解释，未进入LightGBM自变量。覆盖表中`mechanism_analysis_available=True`的分区均已进入本轮APCS-MLR与LightGBM-SHAP机制分析。",
        "",
        "## SOM分区来源差异",
        "",
        markdown_table(contribution_table),
        "",
        "表中p值和`BH_FDR_q`来自三分区Kruskal-Wallis总体检验，`epsilon_squared`为效应量；具体两两差异见`机制主线_SOM分区源贡献差异检验.csv`。",
        "",
        "## SOM分区驱动差异",
        "",
        markdown_table(significant_contrast_table),
        "",
        "该检验比较同一来源的绝对折外SHAP在SOM分区两两之间是否不同。若校正后无显著特征，只能描述各分区排序，不能声称驱动机制发生了统计学改变。",
        "",
        "## 分来源机制",
    ]

    for short in sorted(SOURCE_DEFINITIONS):
        definition = SOURCE_DEFINITIONS[short]
        summary = report_table[report_table["target_short"].eq(short)].iloc[0]
        lines.extend(
            [
                "",
                f"### {short} {definition['source_name']}",
                "",
                f"证据等级：`{summary['mechanism_evidence_grade']}`；空间评估为正的次数为{int(summary['positive_spatial_evaluation_count'])}/3。主要折外SHAP驱动：{summary['top5_OOF_SHAP_drivers']}。",
            ]
        )
        for cluster in sorted(som_cluster_shap["SOM_cluster"].unique()):
            cluster_top = som_cluster_shap[
                som_cluster_shap["target_short"].eq(short)
                & som_cluster_shap["SOM_cluster"].eq(cluster)
            ].nsmallest(5, "rank_within_source_and_cluster")
            rendered = []
            for _, row in cluster_top.iterrows():
                rho = row["within_cluster_feature_SHAP_spearman"]
                if not np.isfinite(rho) or abs(float(rho)) < 0.10:
                    direction_label = "方向弱"
                else:
                    direction_label = "正向" if float(rho) > 0 else "负向"
                rendered.append(f"{row['feature']}({direction_label})")
            lines.append(f"- SOM cluster {int(cluster)}：" + "; ".join(rendered))

        source_interactions = interaction_summary[
            interaction_summary["target_short"].eq(short)
        ].nsmallest(3, "interaction_rank")
        if not source_interactions.empty:
            interaction_text = "; ".join(
                f"{row.feature_1} × {row.feature_2}"
                for row in source_interactions.itertuples()
            )
            lines.append(f"- 主要交互候选：{interaction_text}。")
        source_contrasts = som_shap_contrasts[
            som_shap_contrasts["target_short"].eq(short)
            & som_shap_contrasts["BH_FDR_q_within_source"].lt(0.05)
        ]
        if source_contrasts.empty:
            lines.append("- SOM分区两两驱动强度差异经FDR校正后无显著特征，分区排序仅作描述。")
        else:
            contrast_text = "; ".join(
                f"C{int(row.cluster_1)}-C{int(row.cluster_2)}:{row.feature}"
                for row in source_contrasts.itertuples()
            )
            lines.append(f"- SOM分区驱动强度差异显著的比较：{contrast_text}。")
        source_thresholds = threshold_candidates[
            threshold_candidates["target_short"].eq(short)
            & threshold_candidates["zero_crossing_count"].gt(0)
        ].nsmallest(3, "global_rank")
        if not source_thresholds.empty:
            threshold_text = "; ".join(
                f"{row.feature}≈{row.zero_crossing_candidates}"
                for row in source_thresholds.itertuples()
            )
            lines.append(f"- SHAP零交叉候选：{threshold_text}。这些数值是描述性转折点，不是因果阈值。")

    lines.extend(
        [
            "",
            "## 输出解释",
            "",
            "`机制主线_空间折外SHAP全局重要性.csv`给出折外SHAP重要性、Bootstrap区间及Top10折稳定性；`机制主线_SOM分区SHAP驱动.csv`给出cluster 1/2内部的驱动排序和方向；`机制主线_SOM分区SHAP差异检验.csv`比较两分区驱动强度；`机制主线_SHAP阈值候选.csv`和`机制主线_SHAP交互汇总.csv`分别给出描述性转折点和双因子交互。",
            "",
            "## 论文表述边界",
            "",
            "可表述为“与来源贡献的空间变化相关”“提示潜在非线性驱动路径”“在SOM污染模式间表现出差异”。不能表述为“决定”“导致”或“证明了因果机制”。探索级结果应放入补充材料或在讨论中明确其分割依赖性；只有重复空间评估均为正且全样点折外信号不低于最低解释边界的来源，才适合承担正文核心机制论证。",
        ]
    )
    path = RESULT_DIR / "机制主线_SOM_APCS_LightGBM_SHAP_机制解析报告.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    for directory in [RESULT_DIR, QC_DIR, MODEL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    integration = load_module(PIPELINE_FILE, "mechanism_integration")
    engineering = load_module(FEATURE_ENGINEERING_FILE, "mechanism_engineering")
    if BASE_155_FILE.exists() and SPLIT_155_FILE.exists():
        integration.BASE_FILE = BASE_155_FILE
        integration.SPLIT_FILE = SPLIT_155_FILE
    data, split, _, _, _ = integration.integrate_tables()
    data, _, _ = engineering.add_engineered_features(data)
    data, som_audit, som_coverage = load_som_partition(data)
    write_csv(som_audit, QC_DIR / "机制主线_SOM字段可用性审计.csv")
    write_csv(som_coverage, QC_DIR / "机制主线_SOM样点覆盖.csv")

    detail, selected, selected_specs = select_on_development(integration, data, split)
    fixed_test, fixed_prediction = evaluate_fixed_test(
        integration, data, split, selected_specs
    )
    oof_prediction, shap_long, fold_importance, interactions = cross_fitted_shap(
        integration, data, split, selected_specs
    )
    (
        oof_metrics,
        global_importance,
        direction,
        thresholds,
        interaction_summary,
    ) = summarize_oof(data, oof_prediction, shap_long, fold_importance, interactions)
    threshold_candidates = summarize_threshold_candidates(thresholds, global_importance)
    (
        som_contribution_summary,
        som_contribution_tests,
        som_cluster_shap,
        som_shap_contrasts,
    ) = summarize_som_mechanisms(integration, data, shap_long, global_importance)
    rule_audit, mechanism_summary = physical_review(
        fixed_test,
        selected,
        oof_metrics,
        global_importance,
        direction,
    )
    integrity_rows = []
    for _, short in integration.TARGETS:
        numeric, categorical = source_features(data, short)
        feature_set = set(numeric) | set(categorical)
        integrity_rows.append(
            {
                "target_short": short,
                "all_10_core_features_retained": set(CORE_FEATURES).issubset(feature_set),
                "missing_core_features": "; ".join(sorted(set(CORE_FEATURES) - feature_set)),
                "receptor_metal_predictor_count": len(feature_set & RECEPTOR_METALS),
                "SOM_or_BMU_predictor_count": len(
                    feature_set & {"SOM_cluster", "BMU_node", "BMU_row", "BMU_col"}
                ),
                "parent_metal_offset_used": False,
                "OOF_prediction_sample_count": int(
                    oof_prediction.loc[
                        oof_prediction["target_short"].eq(short), "Sample_ID"
                    ].nunique()
                ),
                "OOF_SHAP_has_SOM_labels": bool(
                    shap_long.loc[
                        shap_long["target_short"].eq(short), "SOM_cluster"
                    ].notna().all()
                ),
            }
        )
    integrity_audit = pd.DataFrame(integrity_rows)

    write_csv(detail, RESULT_DIR / "机制主线_LightGBM开发集候选空间CV.csv")
    write_csv(selected, RESULT_DIR / "机制主线_LightGBM开发集入选模型.csv")
    write_csv(fixed_test, RESULT_DIR / "机制主线_严格外部模型固定测试指标.csv")
    write_csv(fixed_prediction, RESULT_DIR / "机制主线_严格外部模型固定测试预测.csv")
    write_csv(oof_prediction, RESULT_DIR / "机制主线_全样点空间折外预测.csv")
    write_csv(oof_metrics, RESULT_DIR / "机制主线_全样点空间折外指标.csv")
    write_csv(shap_long, RESULT_DIR / "机制主线_空间折外SHAP长表.csv")
    write_csv(fold_importance, RESULT_DIR / "机制主线_空间折外SHAP折级重要性.csv")
    write_csv(global_importance, RESULT_DIR / "机制主线_空间折外SHAP全局重要性.csv")
    write_csv(direction, RESULT_DIR / "机制主线_空间折外SHAP方向稳定性.csv")
    write_csv(thresholds, RESULT_DIR / "机制主线_SHAP响应分箱.csv")
    write_csv(threshold_candidates, RESULT_DIR / "机制主线_SHAP阈值候选.csv")
    write_csv(interaction_summary, RESULT_DIR / "机制主线_SHAP交互汇总.csv")
    write_csv(som_contribution_summary, RESULT_DIR / "机制主线_SOM分区源贡献描述.csv")
    write_csv(som_contribution_tests, RESULT_DIR / "机制主线_SOM分区源贡献差异检验.csv")
    write_csv(som_cluster_shap, RESULT_DIR / "机制主线_SOM分区SHAP驱动.csv")
    write_csv(som_shap_contrasts, RESULT_DIR / "机制主线_SOM分区SHAP差异检验.csv")
    write_csv(rule_audit, RESULT_DIR / "机制主线_来源先验方向逐规则审计.csv")
    write_csv(mechanism_summary, RESULT_DIR / "机制主线_来源机制证据分级.csv")
    write_csv(integrity_audit, QC_DIR / "机制主线_最终完整性审计.csv")
    report_path = write_report(
        selected,
        fixed_test,
        oof_metrics,
        global_importance,
        direction,
        interaction_summary,
        threshold_candidates,
        mechanism_summary,
        som_coverage,
        som_contribution_summary,
        som_contribution_tests,
        som_cluster_shap,
        som_shap_contrasts,
    )

    metadata = {
        "analysis_goal": "driver identification and source-mechanism interpretation",
        "analysis_input_file": str(integration.BASE_FILE),
        "analysis_sample_n": len(data),
        "prediction_goal": False,
        "parent_metal_offset_used": False,
        "receptor_metal_predictor_count": 0,
        "development_n": int(split["split"].isin(["train", "validation"]).sum()),
        "fixed_test_n": int(split["split"].eq("test").sum()),
        "mechanism_SHAP": "full-sample spatial out-of-fold SHAP with fixed development-selected specification",
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "SOM_partition_available": True,
        "SOM_partition_used_as_predictor": False,
        "SOM_partition_use": "post-hoc stratified mechanism interpretation",
        "SOM_clusters_in_full_labels": sorted(
            int(value) for value in som_coverage["SOM_cluster"].tolist()
        ),
        "SOM_clusters_with_APCS_targets": sorted(
            int(value)
            for value in som_coverage.loc[
                som_coverage["APCS_target_sample_count"].gt(0), "SOM_cluster"
            ].tolist()
        ),
        "causal_claim_allowed": False,
    }
    (RESULT_DIR / "机制主线_运行元数据.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report_path)


if __name__ == "__main__":
    main()
