# -*- coding: utf-8 -*-
"""Conditional environmental-mechanism models for APCS-MLR source contributions.

The corresponding parent-metal concentration is used only as a multiplicative
offset. Environmental variables predict the source-allocation ratio. Parent
metals never enter the SHAP feature matrix. An offset-only baseline is reported
so that scale-driven R2 cannot be presented as environmental mechanism skill.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from mandatory_feature_selector import MandatoryPlusSelectKBest


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 20260703
CV_SPLITS = 5

REGULAR_R2 = 0.50
FALLBACK_R2 = 0.45
MAX_R2_GAP = 0.35
MAX_RMSE_TO_MEAN = 0.50
MAX_MAE_TO_MEAN = 0.55
MIN_ENVIRONMENT_INCREMENTAL_CV_R2 = 0.01
MIN_RATIO_OOF_CORRELATION = 0.10

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "输出文件"
RESULT_DIR = OUTPUT_DIR / "模型结果"
MODEL_DIR = OUTPUT_DIR / "模型文件"
QC_DIR = OUTPUT_DIR / "质量控制"
PIPELINE_FILE = SCRIPT_DIR / "11_integrate_auxiliary_and_xgboost.py"

TARGET_PARENT_METAL = {
    "F1": "Cd",
    "F2": "Hg",
    "F3": "Ni",
    "F4": "Cr",
    "F5": "Pb",
}
FORBIDDEN_SHAP_FEATURES = {"As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"}
MANDATORY_ENVIRONMENT_FEATURES = [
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


def load_integration_module():
    spec = importlib.util.spec_from_file_location("integrated_pipeline", PIPELINE_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(PIPELINE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator_array = denominator.to_numpy(dtype=float)
    safe_denominator = np.where(np.abs(denominator_array) < 1e-12, np.nan, denominator_array)
    value = numerator.to_numpy(dtype=float) / safe_denominator
    return pd.Series(value, index=numerator.index).replace([np.inf, -np.inf], np.nan)


def add_engineered_features(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    frame = data.copy()
    definitions: list[tuple[str, str]] = []

    for feature in ["D_Mine", "D_Plant", "D_Road"]:
        log_name = f"FE_log1p_{feature}"
        inverse_name = f"FE_inverse1p_{feature}"
        frame[log_name] = np.log1p(np.clip(frame[feature].astype(float), 0.0, None))
        frame[inverse_name] = 1.0 / (1.0 + np.clip(frame[feature].astype(float), 0.0, None))
        definitions.extend(
            [
                (log_name, f"log1p({feature})"),
                (inverse_name, f"1/(1+{feature})"),
            ]
        )

    distance_columns = ["D_Mine", "D_Plant", "D_Road"]
    frame["FE_nearest_anthropogenic_distance"] = frame[distance_columns].min(axis=1)
    frame["FE_mean_anthropogenic_distance"] = frame[distance_columns].mean(axis=1)
    frame["FE_combined_anthropogenic_proximity"] = sum(
        frame[f"FE_inverse1p_{feature}"] for feature in distance_columns
    )
    definitions.extend(
        [
            ("FE_nearest_anthropogenic_distance", "min(D_Mine,D_Plant,D_Road)"),
            ("FE_mean_anthropogenic_distance", "mean(D_Mine,D_Plant,D_Road)"),
            (
                "FE_combined_anthropogenic_proximity",
                "sum of inverse mine/plant/road distances",
            ),
        ]
    )

    frame["FE_cec_x_clay"] = frame["cec_cmol_kg_0_20cm"] * frame["clay_pct_0_20cm"]
    frame["FE_cec_x_soc"] = frame["cec_cmol_kg_0_20cm"] * frame["soc_g_kg_0_20cm"]
    frame["FE_ph_x_cec"] = frame["PH"] * frame["cec_cmol_kg_0_20cm"]
    frame["FE_ndvi_x_soc"] = frame["NDVI"] * frame["soc_g_kg_0_20cm"]
    frame["FE_elevation_x_slope"] = frame["Elevation"] * frame["Slope"]
    definitions.extend(
        [
            ("FE_cec_x_clay", "CEC x clay"),
            ("FE_cec_x_soc", "CEC x SOC"),
            ("FE_ph_x_cec", "pH x CEC"),
            ("FE_ndvi_x_soc", "NDVI x SOC"),
            ("FE_elevation_x_slope", "elevation x slope"),
        ]
    )

    frame["FE_total_runoff"] = (
        frame["GEE_ERA5_surface_runoff_mm_per_year"]
        + frame["GEE_ERA5_subsurface_runoff_mm_per_year"]
    )
    frame["FE_precip_to_potential_evap"] = safe_divide(
        frame["GEE_ERA5_precip_mm_per_year"],
        frame["GEE_ERA5_potential_evaporation_mm_per_year"].abs() + 1e-6,
    )
    frame["FE_s2_ndvi_range"] = frame["GEE_S2_NDVI_p90"] - frame["GEE_S2_NDVI_p10"]
    frame["FE_s2_ndbi_range"] = frame["GEE_S2_NDBI_p90"] - frame["GEE_S2_NDBI_p10"]
    frame["FE_s2_bsi_range"] = frame["GEE_S2_BSI_p90"] - frame["GEE_S2_BSI_p10"]
    frame["FE_nightlight_x_ndbi"] = (
        frame["GEE_VIIRS_avg_rad_mean"] * frame["GEE_S2_NDBI_mean"]
    )
    frame["FE_longitude_x_latitude"] = frame["Longitude"] * frame["Latitude"]
    definitions.extend(
        [
            ("FE_total_runoff", "ERA5 surface + subsurface runoff"),
            ("FE_precip_to_potential_evap", "precipitation / abs(potential evaporation)"),
            ("FE_s2_ndvi_range", "Sentinel-2 NDVI p90-p10"),
            ("FE_s2_ndbi_range", "Sentinel-2 NDBI p90-p10"),
            ("FE_s2_bsi_range", "Sentinel-2 BSI p90-p10"),
            ("FE_nightlight_x_ndbi", "VIIRS nightlight x Sentinel-2 NDBI"),
            ("FE_longitude_x_latitude", "longitude x latitude"),
        ]
    )

    engineered = [name for name, _ in definitions]
    frame[engineered] = frame[engineered].replace([np.inf, -np.inf], np.nan)
    provenance = pd.DataFrame(definitions, columns=["feature", "definition"])
    provenance["role"] = "engineered_external_driver"
    provenance["uses_receptor_metal"] = False
    return frame, provenance, engineered


def feature_sets(module: Any, gee_columns: list[str], engineered: list[str]):
    return {
        "base_engineered": (module.BASE_NUMERIC + engineered, []),
        "soil_remote_engineered": (
            module.BASE_NUMERIC + module.SOIL_NUMERIC + module.REMOTE_NUMERIC + engineered,
            module.SOIL_CATEGORICAL + module.REMOTE_CATEGORICAL,
        ),
        "gee_engineered": (module.BASE_NUMERIC + gee_columns + engineered, []),
        "integrated_engineered": (
            module.BASE_NUMERIC
            + module.SOIL_NUMERIC
            + module.REMOTE_NUMERIC
            + gee_columns
            + engineered,
            module.SOIL_CATEGORICAL + module.REMOTE_CATEGORICAL,
        ),
    }


def mechanism_candidates(
    module: Any,
    numeric: list[str],
    categorical: list[str],
    xgb_class: type[BaseEstimator] | None,
) -> list[Any]:
    missing_mandatory = sorted(set(MANDATORY_ENVIRONMENT_FEATURES) - set(numeric))
    if missing_mandatory:
        raise ValueError(f"Feature set is missing mandatory variables: {missing_mandatory}")
    mandatory_indices = tuple(numeric.index(name) for name in MANDATORY_ENVIRONMENT_FEATURES)
    extra_feature_counts = [5, 10]
    allowed_base = {
        "RandomForest_leaf5",
        "ExtraTrees_leaf5",
        "GradientBoosting_leaf5",
        "LightGBM_child10",
        "XGBoost_depth2",
    }
    base_candidates = [
        item
        for item in module.candidate_models(
            numeric,
            categorical,
            xgb_class,
            [],
        )
        if item.name in allowed_base
    ]
    candidates = list(base_candidates)
    base_lookup = {item.name: item for item in base_candidates}
    for base_name in ["ExtraTrees_leaf5", "LightGBM_child10", "XGBoost_depth2"]:
        if base_name not in base_lookup:
            continue
        base = base_lookup[base_name]
        for extra_count in extra_feature_counts:
            candidates.append(
                module.Candidate(
                    f"{base_name}_KeepCore_SelectExtraF{extra_count}",
                    f"{base.family}_mandatory_core_selected",
                    Pipeline(
                        [
                            ("preprocessor", module.make_preprocessor(numeric, categorical)),
                            (
                                "selector",
                                MandatoryPlusSelectKBest(
                                    mandatory_indices=mandatory_indices,
                                    extra_feature_count=extra_count,
                                ),
                            ),
                            ("model", clone(base.estimator.named_steps["model"])),
                        ]
                    ),
                )
            )

    conservative_parameters = {
        "n_estimators": 1200,
        "learning_rate": 0.015,
        "num_leaves": 4,
        "max_depth": 2,
        "min_child_samples": 12,
        "reg_alpha": 5.0,
        "reg_lambda": 20.0,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.75,
        "bagging_freq": 1,
        "random_state": RANDOM_STATE,
        "verbosity": -1,
        "n_jobs": 1,
    }
    for objective, suffix in [("huber", "Huber"), ("regression_l1", "L1")]:
        candidates.append(
            module.Candidate(
                f"LightGBM_ultra_regularized_{suffix}",
                "lightgbm_regularized",
                Pipeline(
                    [
                        ("preprocessor", module.make_preprocessor(numeric, categorical)),
                        (
                            "model",
                            LGBMRegressor(objective=objective, **conservative_parameters),
                        ),
                    ]
                ),
            )
        )
        for extra_count in extra_feature_counts:
            candidates.append(
                module.Candidate(
                    f"LightGBM_ultra_regularized_{suffix}_KeepCore_SelectExtraF{extra_count}",
                    "lightgbm_regularized_mandatory_core_selected",
                    Pipeline(
                        [
                            ("preprocessor", module.make_preprocessor(numeric, categorical)),
                            (
                                "selector",
                                MandatoryPlusSelectKBest(
                                    mandatory_indices=mandatory_indices,
                                    extra_feature_count=extra_count,
                                ),
                            ),
                            (
                                "model",
                                LGBMRegressor(objective=objective, **conservative_parameters),
                            ),
                        ]
                    ),
                )
            )
    return candidates


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    mean_value = float(np.mean(truth))
    rmse = float(math.sqrt(mean_squared_error(truth, prediction)))
    mae = float(mean_absolute_error(truth, prediction))
    return {
        "R2": float(r2_score(truth, prediction)),
        "RMSE": rmse,
        "RMSE_to_mean": rmse / mean_value,
        "MAE": mae,
        "MAE_to_mean": mae / mean_value,
    }


def safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    finite = np.isfinite(first) & np.isfinite(second)
    first = first[finite]
    second = second[finite]
    if len(first) < 3 or np.ptp(first) <= 1e-12 or np.ptp(second) <= 1e-12:
        return np.nan
    return float(spearmanr(first, second).statistic)


def cv_baselines(
    y_development: np.ndarray,
    parent_development: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, str, np.ndarray]:
    ratio = y_development / parent_development
    rows = []
    predictions: dict[str, np.ndarray] = {}
    for statistic in ["mean", "median"]:
        prediction = np.full(len(y_development), np.nan, dtype=float)
        for train_relative, validation_relative in folds:
            if statistic == "mean":
                allocation = float(np.mean(ratio[train_relative]))
            else:
                allocation = float(np.median(ratio[train_relative]))
            prediction[validation_relative] = parent_development[validation_relative] * allocation
        metrics = regression_metrics(y_development, prediction)
        rows.append({"baseline": f"parent_metal_x_fold_{statistic}_ratio", **metrics})
        predictions[statistic] = prediction
    table = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True)
    selected_statistic = str(table.loc[0, "baseline"]).split("_")[-2]
    return table, selected_statistic, predictions[selected_statistic]


def benchmark_development(
    module: Any,
    data: pd.DataFrame,
    split: pd.DataFrame,
    gee_columns: list[str],
    engineered: list[str],
    xgb_class: type[BaseEstimator] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], Any]]:
    development_index = split.index[split["split"].isin(["train", "validation"])].to_numpy()
    groups = split.loc[development_index, "spatial_group"].astype(str).to_numpy()
    folds = list(GroupKFold(CV_SPLITS).split(development_index, groups=groups))
    baseline_rows = []
    detail_rows = []
    candidate_lookup: dict[tuple[str, str], Any] = {}

    baselines: dict[str, tuple[float, str]] = {}
    for target, short in module.TARGETS:
        parent = TARGET_PARENT_METAL[short]
        y_development = data.loc[development_index, target].to_numpy(dtype=float)
        parent_development = data.loc[development_index, parent].to_numpy(dtype=float)
        baseline_table, selected_statistic, _ = cv_baselines(
            y_development,
            parent_development,
            folds,
        )
        for _, row in baseline_table.iterrows():
            baseline_rows.append(
                {
                    "target": target,
                    "target_short": short,
                    "parent_metal_offset": parent,
                    "selected_baseline": row["baseline"].endswith(
                        f"_{selected_statistic}_ratio"
                    ),
                    **row.to_dict(),
                }
            )
        best_baseline_r2 = float(baseline_table.iloc[0]["R2"])
        baselines[short] = (best_baseline_r2, selected_statistic)

    for feature_set_name, (numeric, categorical) in feature_sets(
        module, gee_columns, engineered
    ).items():
        X = data[numeric + categorical]
        candidates = mechanism_candidates(module, numeric, categorical, xgb_class)
        for candidate in candidates:
            candidate_lookup[(feature_set_name, candidate.name)] = candidate
            for target, short in module.TARGETS:
                parent = TARGET_PARENT_METAL[short]
                y_development = data.loc[development_index, target].to_numpy(dtype=float)
                parent_development = data.loc[development_index, parent].to_numpy(dtype=float)
                ratio_development = y_development / parent_development
                raw_ratio_prediction = np.full(len(development_index), np.nan, dtype=float)
                baseline_ratio_prediction = np.full(len(development_index), np.nan, dtype=float)

                for train_relative, validation_relative in folds:
                    train_index = development_index[train_relative]
                    validation_index = development_index[validation_relative]
                    fitted = clone(candidate.estimator).fit(
                        X.iloc[train_index],
                        ratio_development[train_relative],
                    )
                    fold_ratio = np.asarray(
                        fitted.predict(X.iloc[validation_index])
                    ).ravel()
                    lower = float(np.quantile(ratio_development[train_relative], 0.01))
                    upper = float(np.quantile(ratio_development[train_relative], 0.99))
                    fold_ratio = np.clip(fold_ratio, lower, upper)
                    raw_ratio_prediction[validation_relative] = fold_ratio
                    if baselines[short][1] == "mean":
                        fold_baseline_ratio = float(
                            np.mean(ratio_development[train_relative])
                        )
                    else:
                        fold_baseline_ratio = float(
                            np.median(ratio_development[train_relative])
                        )
                    baseline_ratio_prediction[validation_relative] = fold_baseline_ratio

                baseline_contribution = parent_development * baseline_ratio_prediction
                environment_delta = parent_development * (
                    raw_ratio_prediction - baseline_ratio_prediction
                )
                denominator = float(np.dot(environment_delta, environment_delta))
                if denominator <= 1e-16:
                    blend_weight = 0.0
                else:
                    blend_weight = float(
                        np.clip(
                            np.dot(
                                y_development - baseline_contribution,
                                environment_delta,
                            )
                            / denominator,
                            0.0,
                            1.0,
                        )
                    )
                ratio_prediction = baseline_ratio_prediction + blend_weight * (
                    raw_ratio_prediction - baseline_ratio_prediction
                )
                contribution_prediction = parent_development * ratio_prediction

                metrics = regression_metrics(y_development, contribution_prediction)
                ratio_correlation = safe_spearman(
                    ratio_development,
                    raw_ratio_prediction,
                )
                incremental_r2 = metrics["R2"] - baselines[short][0]
                mechanism_eligible = bool(
                    incremental_r2 >= MIN_ENVIRONMENT_INCREMENTAL_CV_R2
                    and ratio_correlation >= MIN_RATIO_OOF_CORRELATION
                    and blend_weight > 1e-6
                    and float(np.std(raw_ratio_prediction)) > 1e-8
                )
                detail_rows.append(
                    {
                        "target": target,
                        "target_short": short,
                        "parent_metal_offset": parent,
                        "feature_set": feature_set_name,
                        "candidate": candidate.name,
                        "family": candidate.family,
                        "numeric_feature_count": len(numeric),
                        "categorical_feature_count": len(categorical),
                        "development_spatial_group_cv_R2": metrics["R2"],
                        "development_spatial_group_cv_RMSE_to_mean": metrics[
                            "RMSE_to_mean"
                        ],
                        "development_spatial_group_cv_MAE_to_mean": metrics[
                            "MAE_to_mean"
                        ],
                        "offset_only_baseline_cv_R2": baselines[short][0],
                        "environment_incremental_cv_R2": incremental_r2,
                        "environment_blend_weight": blend_weight,
                        "allocation_ratio_oof_spearman": ratio_correlation,
                        "allocation_ratio_prediction_sd": float(
                            np.std(raw_ratio_prediction)
                        ),
                        "mechanism_selection_eligible": mechanism_eligible,
                        "test_target_used_for_selection": False,
                        "receptor_metal_in_shap_features": False,
                    }
                )

    return pd.DataFrame(detail_rows), pd.DataFrame(baseline_rows), candidate_lookup


def select_candidates(detail: pd.DataFrame) -> pd.DataFrame:
    selected_rows = []
    for short, group in detail.groupby("target_short", sort=True):
        eligible = group[group["mechanism_selection_eligible"]]
        selection_pool = eligible if not eligible.empty else group
        row = selection_pool.sort_values(
            [
                "development_spatial_group_cv_R2",
                "environment_incremental_cv_R2",
                "allocation_ratio_oof_spearman",
            ],
            ascending=False,
        ).iloc[0].copy()
        row["selected_from_mechanism_eligible_pool"] = not eligible.empty
        selected_rows.append(row)
    return pd.DataFrame(selected_rows).reset_index(drop=True)


def transformed_features(
    fitted: Pipeline,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    preprocessor = fitted.named_steps["preprocessor"]
    names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
    transformed = preprocessor.transform(X)
    if "selector" in fitted.named_steps:
        selector = fitted.named_steps["selector"]
        transformed = selector.transform(transformed)
        names = names[selector.get_support()]
    return np.asarray(transformed, dtype=float), names


def tree_shap_values(
    model: BaseEstimator,
    background: np.ndarray,
    evaluation: np.ndarray,
    feature_names: np.ndarray,
) -> tuple[np.ndarray, str]:
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(evaluation)
        if isinstance(values, list):
            values = values[0]
        values = np.squeeze(np.asarray(values, dtype=float))
        if values.ndim != 2:
            raise ValueError(f"Unexpected SHAP shape: {values.shape}")
        return values, "TreeExplainer"
    except Exception:
        background_frame = pd.DataFrame(background, columns=feature_names)
        evaluation_frame = pd.DataFrame(evaluation, columns=feature_names)
        explainer = shap.Explainer(
            model.predict,
            shap.sample(background_frame, min(40, len(background_frame)), random_state=RANDOM_STATE),
            algorithm="permutation",
        )
        explanation = explainer(
            evaluation_frame,
            max_evals=max(2 * len(feature_names) + 1, 101),
        )
        values = np.squeeze(np.asarray(explanation.values, dtype=float))
        if values.ndim != 2:
            raise ValueError(f"Unexpected SHAP shape: {values.shape}")
        return values, "PermutationExplainer_fallback"


def evaluate_selected(
    module: Any,
    data: pd.DataFrame,
    split: pd.DataFrame,
    gee_columns: list[str],
    engineered: list[str],
    selected: pd.DataFrame,
    baseline_detail: pd.DataFrame,
    candidate_lookup: dict[tuple[str, str], Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    development_index = split.index[split["split"].isin(["train", "validation"])].to_numpy()
    test_index = split.index[split["split"].eq("test")].to_numpy()
    sets = feature_sets(module, gee_columns, engineered)
    metric_rows = []
    prediction_rows = []
    shap_global_rows = []
    shap_direction_rows = []

    for _, selected_row in selected.iterrows():
        short = str(selected_row["target_short"])
        target = str(selected_row["target"])
        parent = TARGET_PARENT_METAL[short]
        feature_set_name = str(selected_row["feature_set"])
        candidate_name = str(selected_row["candidate"])
        numeric, categorical = sets[feature_set_name]
        X = data[numeric + categorical]
        candidate = candidate_lookup[(feature_set_name, candidate_name)]

        y = data[target].to_numpy(dtype=float)
        parent_values = data[parent].to_numpy(dtype=float)
        ratio_development = y[development_index] / parent_values[development_index]
        fitted = clone(candidate.estimator).fit(X.iloc[development_index], ratio_development)
        raw_ratio_prediction = np.asarray(fitted.predict(X)).ravel()
        lower = float(np.quantile(ratio_development, 0.01))
        upper = float(np.quantile(ratio_development, 0.99))
        raw_ratio_prediction = np.clip(raw_ratio_prediction, lower, upper)

        baseline_source = baseline_detail[
            (baseline_detail["target_short"].eq(short))
            & (baseline_detail["selected_baseline"].astype(bool))
        ].iloc[0]
        baseline_statistic = str(baseline_source["baseline"]).split("_")[-2]
        if baseline_statistic == "mean":
            allocation_baseline = float(np.mean(ratio_development))
        else:
            allocation_baseline = float(np.median(ratio_development))
        baseline_prediction = parent_values * allocation_baseline
        blend_weight = float(selected_row["environment_blend_weight"])
        ratio_prediction = allocation_baseline + blend_weight * (
            raw_ratio_prediction - allocation_baseline
        )
        contribution_prediction = parent_values * ratio_prediction

        train_metrics = regression_metrics(y[development_index], contribution_prediction[development_index])
        test_metrics = regression_metrics(y[test_index], contribution_prediction[test_index])
        baseline_test_metrics = regression_metrics(y[test_index], baseline_prediction[test_index])
        r2_gap = train_metrics["R2"] - test_metrics["R2"]

        quantitative_regular = bool(
            test_metrics["R2"] >= REGULAR_R2
            and r2_gap <= MAX_R2_GAP
            and test_metrics["RMSE_to_mean"] < MAX_RMSE_TO_MEAN
            and test_metrics["MAE_to_mean"] < MAX_MAE_TO_MEAN
        )
        quantitative_fallback = bool(
            test_metrics["R2"] >= FALLBACK_R2
            and r2_gap <= MAX_R2_GAP
            and test_metrics["RMSE_to_mean"] < MAX_RMSE_TO_MEAN
            and test_metrics["MAE_to_mean"] < MAX_MAE_TO_MEAN
        )

        transformed_all, feature_names = transformed_features(fitted, X)
        feature_name_set = {str(name) for name in feature_names}
        missing_mandatory_features = [
            name for name in MANDATORY_ENVIRONMENT_FEATURES if name not in feature_name_set
        ]
        mandatory_all_present = not missing_mandatory_features
        shap_values, explainer_name = tree_shap_values(
            fitted.named_steps["model"],
            transformed_all[development_index],
            transformed_all,
            feature_names,
        )
        shap_values = shap_values * blend_weight
        dev_importance = np.mean(np.abs(shap_values[development_index]), axis=0)
        test_importance = np.mean(np.abs(shap_values[test_index]), axis=0)
        dev_rank = pd.Series(dev_importance).rank(method="min", ascending=False).to_numpy()
        test_rank = pd.Series(test_importance).rank(method="min", ascending=False).to_numpy()
        top_count = min(10, len(feature_names))
        top_dev = set(np.argsort(-dev_importance)[:top_count])
        top_test = set(np.argsort(-test_importance)[:top_count])
        top_overlap = len(top_dev & top_test) / max(len(top_dev | top_test), 1)

        forbidden_present = any(str(name) in FORBIDDEN_SHAP_FEATURES for name in feature_names)
        shap_nonzero = bool(float(np.sum(test_importance)) > 1e-12)
        technical_precheck = bool(
            not forbidden_present
            and mandatory_all_present
            and shap_nonzero
            and float(selected_row["environment_incremental_cv_R2"])
            >= MIN_ENVIRONMENT_INCREMENTAL_CV_R2
            and float(selected_row["allocation_ratio_oof_spearman"])
            >= MIN_RATIO_OOF_CORRELATION
            and top_overlap >= 0.20
            and test_metrics["R2"] - baseline_test_metrics["R2"] >= 0.0
        )
        if quantitative_regular:
            quantitative_tier = "regular_quantitative_pass"
        elif quantitative_fallback:
            quantitative_tier = "fragmented_source_fallback_quantitative_pass"
        else:
            quantitative_tier = "quantitative_fail"
        if quantitative_tier != "quantitative_fail" and technical_precheck:
            final_status = f"{quantitative_tier}_SHAP_domain_review_pending"
        elif quantitative_tier != "quantitative_fail":
            final_status = f"{quantitative_tier}_environment_increment_not_supported"
        else:
            final_status = "not_qualified"

        metric_rows.append(
            {
                "target": target,
                "target_short": short,
                "parent_metal_offset": parent,
                "feature_set": feature_set_name,
                "selected_candidate": candidate_name,
                "development_spatial_group_cv_R2": selected_row[
                    "development_spatial_group_cv_R2"
                ],
                "offset_only_baseline_cv_R2": selected_row["offset_only_baseline_cv_R2"],
                "environment_incremental_cv_R2": selected_row[
                    "environment_incremental_cv_R2"
                ],
                "environment_blend_weight": blend_weight,
                "allocation_ratio_oof_spearman": selected_row[
                    "allocation_ratio_oof_spearman"
                ],
                "train_R2": train_metrics["R2"],
                "test_R2": test_metrics["R2"],
                "train_test_R2_gap": r2_gap,
                "test_RMSE": test_metrics["RMSE"],
                "test_RMSE_to_mean": test_metrics["RMSE_to_mean"],
                "test_MAE": test_metrics["MAE"],
                "test_MAE_to_mean": test_metrics["MAE_to_mean"],
                "offset_only_test_R2": baseline_test_metrics["R2"],
                "test_R2_increment_over_offset_baseline": test_metrics["R2"]
                - baseline_test_metrics["R2"],
                "quantitative_regular_pass": quantitative_regular,
                "quantitative_fallback_pass": quantitative_fallback,
                "SHAP_explainer": explainer_name,
                "mandatory_environment_feature_count": len(MANDATORY_ENVIRONMENT_FEATURES),
                "mandatory_environment_features_present": len(MANDATORY_ENVIRONMENT_FEATURES)
                - len(missing_mandatory_features),
                "mandatory_environment_all_present": mandatory_all_present,
                "missing_mandatory_environment_features": ",".join(
                    missing_mandatory_features
                ),
                "SHAP_top10_dev_test_jaccard": top_overlap,
                "SHAP_technical_precheck": technical_precheck,
                "SHAP_physical_logic_status": "pending_F1_F5_source_identity_and_domain_review",
                "final_status": final_status,
                "parent_metal_in_SHAP_features": forbidden_present,
                "valid_scope": "conditional source-allocation mechanism given measured parent metal",
                "valid_as_strict_external_only_forecast": False,
            }
        )

        prediction_rows.append(
            pd.DataFrame(
                {
                    "target": target,
                    "target_short": short,
                    "Sample_ID": data["Sample_ID"].astype(str),
                    "split": split["split"].astype(str),
                    "spatial_group": split["spatial_group"].astype(str),
                    "parent_metal": parent,
                    "parent_metal_value": parent_values,
                    "observed_source_contribution": y,
                    "predicted_allocation_ratio": ratio_prediction,
                    "raw_environment_model_ratio": raw_ratio_prediction,
                    "predicted_source_contribution": contribution_prediction,
                    "offset_only_prediction": baseline_prediction,
                    "conditional_residual": y - contribution_prediction,
                    "is_test": split["split"].eq("test"),
                }
            )
        )

        for index, feature in enumerate(feature_names):
            shap_global_rows.append(
                {
                    "target_short": short,
                    "feature": str(feature),
                    "mean_abs_SHAP_development": float(dev_importance[index]),
                    "mean_abs_SHAP_test": float(test_importance[index]),
                    "rank_development": int(dev_rank[index]),
                    "rank_test": int(test_rank[index]),
                    "SHAP_scale": "source_allocation_ratio",
                    "parent_metal_feature": False,
                }
            )
            development_direction = safe_spearman(
                transformed_all[development_index, index],
                shap_values[development_index, index],
            )
            test_direction = safe_spearman(
                transformed_all[test_index, index],
                shap_values[test_index, index],
            )
            direction_stable = bool(
                np.isfinite(development_direction)
                and np.isfinite(test_direction)
                and (
                    abs(development_direction) < 0.10
                    or abs(test_direction) < 0.10
                    or np.sign(development_direction) == np.sign(test_direction)
                )
            )
            shap_direction_rows.append(
                {
                    "target_short": short,
                    "feature": str(feature),
                    "development_feature_SHAP_spearman": development_direction,
                    "test_feature_SHAP_spearman": test_direction,
                    "direction_stable": direction_stable,
                    "physical_logic_review": "requires actual source identity and regional knowledge",
                }
            )

        joblib.dump(
            {
                "ratio_model": fitted,
                "target": target,
                "target_short": short,
                "parent_metal_offset": parent,
                "numeric_features": numeric,
                "categorical_features": categorical,
                "mandatory_environment_features": MANDATORY_ENVIRONMENT_FEATURES,
                "mandatory_environment_all_present": mandatory_all_present,
                "ratio_clip_01_99": [lower, upper],
                "environment_blend_weight": blend_weight,
                "baseline_allocation_ratio": allocation_baseline,
                "prediction_formula": "parent_metal * (baseline_ratio + weight * (environment_ratio - baseline_ratio))",
                "SHAP_scope": "environmental allocation ratio only; parent metal excluded",
            },
            MODEL_DIR / f"Conditional_environment_mechanism_{short}.joblib",
        )

    return (
        pd.DataFrame(metric_rows),
        pd.concat(prediction_rows, ignore_index=True),
        pd.DataFrame(shap_global_rows),
        pd.DataFrame(shap_direction_rows),
    )


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(metrics: pd.DataFrame, shap_global: pd.DataFrame, xgb_version: str) -> Path:
    top_shap = (
        shap_global.sort_values(["target_short", "mean_abs_SHAP_test"], ascending=[True, False])
        .groupby("target_short", as_index=False)
        .head(5)
        .groupby("target_short")["feature"]
        .apply(lambda values: ", ".join(values.astype(str)))
        .reset_index(name="test_top5_environment_SHAP")
    )
    report_table = metrics.merge(top_shap, on="target_short", how="left")
    report_lines = [
        "# APCS-MLR 条件环境机制模型分层验收报告",
        "",
        "## 方法边界",
        "",
        "对应母体金属只作为乘法偏置量，用于恢复来源贡献的总量尺度；它没有进入模型特征矩阵和 SHAP 排名。环境树模型预测来源分配比例。该路线适用于已测得母体金属浓度条件下的来源分配与机制分析，不是无需化学测量的严格外部环境预测。",
        "",
        "所有候选均通过 84 个开发样点的空间 GroupKFold 选择，候选排序不读取测试目标。固定测试集用于最终复核。",
        "",
        "## 分层验收",
        "",
        markdown_table(
            report_table[
                [
                    "target_short",
                    "selected_candidate",
                    "development_spatial_group_cv_R2",
                    "environment_incremental_cv_R2",
                    "environment_blend_weight",
                    "test_R2",
                    "train_test_R2_gap",
                    "test_RMSE_to_mean",
                    "test_MAE_to_mean",
                    "mandatory_environment_features_present",
                    "SHAP_technical_precheck",
                    "final_status",
                    "test_top5_environment_SHAP",
                ]
            ]
        ),
        "",
        "## 判定规则",
        "",
        f"- 常规档：测试 R2 >= {REGULAR_R2:.2f}、训练-测试 R2 差 <= {MAX_R2_GAP:.2f}、RMSE/均值 < {MAX_RMSE_TO_MEAN:.2f}、MAE/均值 < {MAX_MAE_TO_MEAN:.2f}。",
        f"- 碎片化兜底档：仅将 R2 放宽到 {FALLBACK_R2:.2f}，其余约束不变。",
        f"- 环境机制技术预检还要求相对偏置量基线的空间 CV 增量 R2 >= {MIN_ENVIRONMENT_INCREMENTAL_CV_R2:.2f}、分配比例折外 Spearman >= {MIN_RATIO_OOF_CORRELATION:.2f}，且 SHAP 非零、无受体金属、开发/测试 Top10 有基本重叠。",
        "- F1-F5 的实际污染源类型尚未在输入文件中提供，因此程序不会自动宣称 SHAP 物理逻辑最终通过；需要结合源类型和区域事实确认方向。",
        "",
        "## 解释注意",
        "",
        "必须同时阅读 offset_only_test_R2 与 test_R2_increment_over_offset_baseline。若总 R2 很高但环境增量不稳定，应表述为母体金属控制下的条件预测，不能把全部 R2 归因于土地利用、CEC、地质或 GEE 因子。",
        "",
        f"XGBoost 版本：{xgb_version}；CatBoost 未作为必要依赖，本轮已覆盖 XGBoost、保守 LightGBM、稳健梯度提升、随机森林和极端随机树。",
    ]
    path = RESULT_DIR / "条件环境机制模型_分层验收报告.md"
    path.write_text("\n".join(report_lines), encoding="utf-8")
    return path


def main() -> None:
    for directory in [RESULT_DIR, MODEL_DIR, QC_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    module = load_integration_module()
    data, split, _, _, gee_columns = module.integrate_tables()
    data, engineered_provenance, engineered = add_engineered_features(data)
    xgb_class, xgb_version = module.load_xgboost()

    detail, baselines, candidate_lookup = benchmark_development(
        module,
        data,
        split,
        gee_columns,
        engineered,
        xgb_class,
    )
    selected = select_candidates(detail)
    metrics, predictions, shap_global, shap_direction = evaluate_selected(
        module,
        data,
        split,
        gee_columns,
        engineered,
        selected,
        baselines,
        candidate_lookup,
    )

    write_csv(engineered_provenance, QC_DIR / "条件环境机制模型_复合特征定义.csv")
    write_csv(detail, RESULT_DIR / "条件环境机制模型_开发集空间CV明细.csv")
    write_csv(baselines, RESULT_DIR / "条件环境机制模型_偏置量基线CV.csv")
    write_csv(selected, RESULT_DIR / "条件环境机制模型_开发集入选候选.csv")
    write_csv(metrics, RESULT_DIR / "条件环境机制模型_固定测试集验收.csv")
    write_csv(predictions, RESULT_DIR / "条件环境机制模型_全样点预测.csv")
    write_csv(shap_global, RESULT_DIR / "条件环境机制模型_SHAP全局重要性.csv")
    write_csv(shap_direction, RESULT_DIR / "条件环境机制模型_SHAP方向稳定性.csv")
    report_path = write_report(metrics, shap_global, xgb_version)

    metadata = {
        "random_state": RANDOM_STATE,
        "development_n": int(split["split"].isin(["train", "validation"]).sum()),
        "test_n": int(split["split"].eq("test").sum()),
        "selection_cv": "spatial GroupKFold on development only",
        "test_target_used_for_candidate_selection": False,
        "thresholds": {
            "regular_test_R2": REGULAR_R2,
            "fallback_test_R2": FALLBACK_R2,
            "maximum_train_test_R2_gap": MAX_R2_GAP,
            "maximum_RMSE_to_mean": MAX_RMSE_TO_MEAN,
            "maximum_MAE_to_mean": MAX_MAE_TO_MEAN,
        },
        "parent_metal_role": "multiplicative offset only; excluded from SHAP",
        "mandatory_environment_features": MANDATORY_ENVIRONMENT_FEATURES,
        "mandatory_feature_policy": "always retained; automatic selection applies only to supplementary features",
        "strict_external_only_forecast": False,
        "xgboost_version": xgb_version,
        "quantitative_regular_pass_count": int(metrics["quantitative_regular_pass"].sum()),
        "quantitative_fallback_pass_count": int(metrics["quantitative_fallback_pass"].sum()),
        "SHAP_technical_precheck_count": int(metrics["SHAP_technical_precheck"].sum()),
        "SHAP_domain_logic_final": "pending actual F1-F5 source identities",
    }
    (RESULT_DIR / "条件环境机制模型_运行元数据.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report_path)


if __name__ == "__main__":
    main()
