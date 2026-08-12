# -*- coding: utf-8 -*-
"""Integrate soil/geology/land-use CSVs and benchmark leakage-safe models.

The original input files are read-only. A processed modeling table is written to
``输出文件/中间数据``. Candidate selection uses only the existing 84-sample
development set and spatial-group cross-validation. The 21-sample locked test
set is not evaluated unless a candidate first reaches the declared development
promotion gate.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 20260703
CV_SPLITS = 5
PROMOTION_R2 = 0.60
PROMOTION_RMSE_TO_MEAN = 0.25

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
INPUT_DIR = PROJECT_DIR / "输入文件"
OUTPUT_DIR = PROJECT_DIR / "输出文件"
INTERMEDIATE_DIR = OUTPUT_DIR / "中间数据"
RESULT_DIR = OUTPUT_DIR / "模型结果"
QC_DIR = OUTPUT_DIR / "质量控制"
MODEL_DIR = OUTPUT_DIR / "模型文件"
VENDOR_DIR = SCRIPT_DIR / ".vendor"

BASE_FILE = INPUT_DIR / "Light-data.csv"
SOIL_FILE = INPUT_DIR / "原始数据表层_补齐土壤地质属性.csv"
LAND_FILE = INPUT_DIR / "sample_points_landuse_202307.csv"
GEE_FILE = INPUT_DIR / "GEE_环境协变量_2018_2023.csv"
SPLIT_FILE = INTERMEDIATE_DIR / "建模数据_F1_五源严格版.csv"

TARGETS = [
    ("Cd_F1_conc", "F1"),
    ("Hg_F2_conc", "F2"),
    ("Ni_F3_conc", "F3"),
    ("Cr_F4_conc", "F4"),
    ("Pb_F5_conc", "F5"),
]
RECEPTOR_METALS = ["As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"]

BASE_NUMERIC = [
    "Longitude",
    "Latitude",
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
SOIL_NUMERIC = ["clay_pct_0_20cm", "cec_cmol_kg_0_20cm", "soc_g_kg_0_20cm"]
SOIL_CATEGORICAL = ["soil_type_inferred_cn", "geology_unit"]
REMOTE_NUMERIC = [
    "DW_confidence",
    "NDVI_202307",
    "S2_blue",
    "S2_green",
    "S2_nir",
    "S2_red",
    "S2_swir1",
    "S2_swir2",
    "S2_NDWI",
    "S2_NDBI",
    "S2_BSI",
    "S2_EVI",
]
REMOTE_CATEGORICAL = ["DW_class_en", "DW_confidence_flag"]


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    estimator: BaseEstimator


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def ensure_unique_ids(frame: pd.DataFrame, label: str) -> None:
    if "Sample_ID" not in frame.columns:
        raise KeyError(f"{label} 缺少 Sample_ID。")
    duplicated = frame.loc[frame["Sample_ID"].duplicated(), "Sample_ID"].astype(str).tolist()
    if duplicated:
        raise ValueError(f"{label} 存在重复 Sample_ID：{duplicated[:10]}")


def load_xgboost() -> tuple[type[BaseEstimator] | None, str]:
    if not VENDOR_DIR.exists():
        return None, "not_installed"
    # System NumPy/SciPy are already imported. Adding the local vendor path now
    # avoids shadowing the tested scientific stack with pip's bundled copies.
    if str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    try:
        import xgboost  # type: ignore

        return xgboost.XGBRegressor, str(xgboost.__version__)
    except Exception as exc:  # pragma: no cover - environment-specific fallback
        return None, f"import_failed:{type(exc).__name__}:{exc}"


def validate_overlap(base: pd.DataFrame, auxiliary: pd.DataFrame, label: str) -> list[dict[str, Any]]:
    matched = base[["Sample_ID", "Longitude", "Latitude"]].merge(
        auxiliary,
        on="Sample_ID",
        how="left",
        suffixes=("_base", f"_{label}"),
        indicator=True,
        validate="one_to_one",
    )
    if not matched["_merge"].eq("both").all():
        missing = matched.loc[matched["_merge"].ne("both"), "Sample_ID"].astype(str).tolist()
        raise ValueError(f"{label} 未匹配样点：{missing}")
    longitude_difference = (matched["Longitude_base"] - matched[f"Longitude_{label}"]).abs()
    latitude_difference = (matched["Latitude_base"] - matched[f"Latitude_{label}"]).abs()
    if longitude_difference.max() > 1e-9 or latitude_difference.max() > 1e-9:
        raise ValueError(f"{label} 与 Light-data.csv 坐标不一致。")
    return [
        {
            "source": label,
            "source_rows": len(auxiliary),
            "base_rows": len(base),
            "matched_base_rows": int(matched["_merge"].eq("both").sum()),
            "extra_source_rows_without_target": int(len(set(auxiliary["Sample_ID"]) - set(base["Sample_ID"]))),
            "duplicate_sample_id": int(auxiliary["Sample_ID"].duplicated().sum()),
            "max_abs_longitude_difference": float(longitude_difference.max()),
            "max_abs_latitude_difference": float(latitude_difference.max()),
        }
    ]


def integrate_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    for path in [BASE_FILE, SOIL_FILE, LAND_FILE, GEE_FILE, SPLIT_FILE]:
        if not path.exists():
            raise FileNotFoundError(path)
    base = pd.read_csv(BASE_FILE)
    soil = pd.read_csv(SOIL_FILE)
    land = pd.read_csv(LAND_FILE)
    gee = pd.read_csv(GEE_FILE)
    split = pd.read_csv(SPLIT_FILE)
    for frame, label in [(base, "base"), (soil, "soil"), (land, "landuse"), (gee, "gee")]:
        ensure_unique_ids(frame, label)

    audit_rows = (
        validate_overlap(base, soil, "soil")
        + validate_overlap(base, land, "landuse")
        + validate_overlap(base, gee, "gee")
    )
    if len(split) != len(base) or not np.array_equal(split["sample_id"].astype(str), base["Sample_ID"].astype(str)):
        raise ValueError("锁定划分与 Light-data.csv 不一致。")

    soil_columns = [
        "Sample_ID",
        "clay_pct_0_20cm",
        "cec_cmol_kg_0_20cm",
        "soc_g_kg_0_20cm",
        "organic_matter_g_kg_0_20cm",
        "organic_matter_pct_0_20cm",
        "texture_class_by_clay",
        "soil_type_inferred_cn",
        "geology_unit",
        "geology_lithology",
        "geology_age",
        "parent_material",
    ]
    land_columns = [
        "Sample_ID",
        "DW_class_en",
        "DW_class_zh",
        "DW_confidence",
        "DW_confidence_flag",
        "DW_label",
        "NDVI_202307",
        "S2_blue",
        "S2_green",
        "S2_nir",
        "S2_red",
        "S2_swir1",
        "S2_swir2",
        "extraction_date_start",
        "extraction_date_end",
    ]
    integrated = base.merge(soil[soil_columns], on="Sample_ID", validate="one_to_one")
    integrated = integrated.merge(land[land_columns], on="Sample_ID", validate="one_to_one")
    gee_columns = [column for column in gee.columns if column.startswith("GEE_")]
    if not gee_columns:
        raise ValueError("GEE环境协变量表没有 GEE_ 前缀字段。")
    integrated = integrated.merge(gee[["Sample_ID", *gee_columns]], on="Sample_ID", validate="one_to_one")
    # JRC masks non-water pixels. For these two historical water summaries,
    # masked means no mapped surface-water signal within the sample buffer.
    for column in ["GEE_JRC_water_occurrence", "GEE_JRC_water_seasonality"]:
        if column in integrated.columns:
            integrated[column] = integrated[column].fillna(0.0)

    epsilon = 1e-9
    integrated["S2_NDWI"] = (integrated["S2_green"] - integrated["S2_nir"]) / (
        integrated["S2_green"] + integrated["S2_nir"] + epsilon
    )
    integrated["S2_NDBI"] = (integrated["S2_swir1"] - integrated["S2_nir"]) / (
        integrated["S2_swir1"] + integrated["S2_nir"] + epsilon
    )
    integrated["S2_BSI"] = (
        (integrated["S2_swir1"] + integrated["S2_red"])
        - (integrated["S2_nir"] + integrated["S2_blue"])
    ) / (
        (integrated["S2_swir1"] + integrated["S2_red"])
        + (integrated["S2_nir"] + integrated["S2_blue"])
        + epsilon
    )
    integrated["S2_EVI"] = 2.5 * (integrated["S2_nir"] - integrated["S2_red"]) / (
        integrated["S2_nir"]
        + 6.0 * integrated["S2_red"]
        - 7.5 * integrated["S2_blue"]
        + 1.0
        + epsilon
    )

    provenance_rows: list[dict[str, Any]] = []
    for column in integrated.columns:
        if column in base.columns:
            source = BASE_FILE.name
        elif column in soil_columns:
            source = SOIL_FILE.name
        elif column in land_columns:
            source = LAND_FILE.name
        elif column in gee_columns:
            source = GEE_FILE.name
        else:
            source = "derived_from_Sentinel2_bands"
        if column in [item[0] for item in TARGETS]:
            role = "target"
        elif column in RECEPTOR_METALS:
            role = "excluded_receptor_chemistry_leakage"
        elif column in BASE_NUMERIC + SOIL_NUMERIC + SOIL_CATEGORICAL + REMOTE_NUMERIC + REMOTE_CATEGORICAL + gee_columns:
            role = "environment_predictor"
        elif column in ["Sample_ID", "Depth_Category"]:
            role = "identifier_or_stratum"
        else:
            role = "retained_metadata_or_redundant_not_modeled"
        provenance_rows.append(
            {
                "column": column,
                "source_file": source,
                "role": role,
                "used_as_predictor": role == "environment_predictor",
                "missing_count": int(integrated[column].isna().sum()),
                "unique_count": int(integrated[column].nunique(dropna=True)),
            }
        )

    return integrated, split, pd.DataFrame(audit_rows), pd.DataFrame(provenance_rows), gee_columns


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidate_models(
    numeric: list[str],
    categorical: list[str],
    xgb_class: type[BaseEstimator] | None,
    selection_counts: list[int],
) -> list[Candidate]:
    preprocessor = make_preprocessor(numeric, categorical)
    candidates: list[Candidate] = [
        Candidate(
            "Ridge_alpha100",
            "ridge",
            TransformedTargetRegressor(
                regressor=Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=100.0))]),
                transformer=StandardScaler(),
            ),
        ),
        Candidate(
            "SVR_C1",
            "support_vector",
            TransformedTargetRegressor(
                regressor=Pipeline(
                    [("preprocessor", preprocessor), ("model", SVR(C=1.0, gamma="scale", epsilon=0.08))]
                ),
                transformer=StandardScaler(),
            ),
        ),
        Candidate(
            "RandomForest_leaf5",
            "random_forest",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=500,
                            min_samples_leaf=5,
                            max_features=0.7,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "ExtraTrees_leaf5",
            "extra_trees",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=500,
                            min_samples_leaf=5,
                            max_features=0.7,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "GradientBoosting_leaf5",
            "gradient_boosting",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        GradientBoostingRegressor(
                            n_estimators=400,
                            learning_rate=0.03,
                            max_depth=2,
                            min_samples_leaf=5,
                            loss="huber",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        Candidate(
            "LightGBM_child10",
            "lightgbm",
            Pipeline(
                [
                    ("preprocessor", preprocessor),
                    (
                        "model",
                        LGBMRegressor(
                            objective="regression",
                            n_estimators=500,
                            learning_rate=0.03,
                            num_leaves=7,
                            max_depth=3,
                            min_child_samples=10,
                            reg_alpha=5.0,
                            reg_lambda=10.0,
                            feature_fraction=0.8,
                            bagging_fraction=0.8,
                            bagging_freq=1,
                            random_state=RANDOM_STATE,
                            verbosity=-1,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
    ]
    if xgb_class is not None:
        xgb_kwargs = {
            "objective": "reg:squarederror",
            "n_estimators": 350,
            "learning_rate": 0.03,
            "max_depth": 2,
            "min_child_weight": 3,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "colsample_bytree": 0.9,
            "subsample": 0.9,
            "tree_method": "hist",
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
            "verbosity": 0,
        }
        candidates.append(
            Candidate(
                "XGBoost_depth2",
                "xgboost",
                Pipeline([("preprocessor", preprocessor), ("model", xgb_class(**xgb_kwargs))]),
            )
        )
        for feature_count in selection_counts:
            candidates.append(
                Candidate(
                    f"XGBoost_depth2_SelectF{feature_count}",
                    "xgboost_selected",
                    Pipeline(
                        [
                            ("preprocessor", preprocessor),
                            ("selector", SelectKBest(f_regression, k=feature_count)),
                            ("model", xgb_class(**xgb_kwargs)),
                        ]
                    ),
                )
            )
    for feature_count in selection_counts:
        candidates.extend(
            [
                Candidate(
                    f"ExtraTrees_leaf5_SelectF{feature_count}",
                    "extra_trees_selected",
                    Pipeline(
                        [
                            ("preprocessor", preprocessor),
                            ("selector", SelectKBest(f_regression, k=feature_count)),
                            (
                                "model",
                                ExtraTreesRegressor(
                                    n_estimators=500,
                                    min_samples_leaf=5,
                                    max_features=0.7,
                                    random_state=RANDOM_STATE,
                                    n_jobs=1,
                                ),
                            ),
                        ]
                    ),
                ),
                Candidate(
                    f"LightGBM_child10_SelectF{feature_count}",
                    "lightgbm_selected",
                    Pipeline(
                        [
                            ("preprocessor", preprocessor),
                            ("selector", SelectKBest(f_regression, k=feature_count)),
                            (
                                "model",
                                LGBMRegressor(
                                    objective="regression",
                                    n_estimators=500,
                                    learning_rate=0.03,
                                    num_leaves=7,
                                    max_depth=3,
                                    min_child_samples=10,
                                    reg_alpha=5.0,
                                    reg_lambda=10.0,
                                    feature_fraction=0.8,
                                    bagging_fraction=0.8,
                                    bagging_freq=1,
                                    random_state=RANDOM_STATE,
                                    verbosity=-1,
                                    n_jobs=1,
                                ),
                            ),
                        ]
                    ),
                ),
            ]
        )
    return candidates


def benchmark(
    integrated: pd.DataFrame,
    split: pd.DataFrame,
    xgb_class: type[BaseEstimator] | None,
    gee_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_sets = {
        "base_external": (BASE_NUMERIC, []),
        "base_plus_cec": (BASE_NUMERIC + ["cec_cmol_kg_0_20cm"], []),
        "base_plus_soil_geology": (BASE_NUMERIC + SOIL_NUMERIC, SOIL_CATEGORICAL),
        "base_plus_remote_sensing": (BASE_NUMERIC + REMOTE_NUMERIC, REMOTE_CATEGORICAL),
        "base_plus_gee_multitemporal": (BASE_NUMERIC + gee_columns, []),
        "integrated_all": (
            BASE_NUMERIC + SOIL_NUMERIC + REMOTE_NUMERIC + gee_columns,
            SOIL_CATEGORICAL + REMOTE_CATEGORICAL,
        ),
    }
    development_index = split.index[split["split"].isin(["train", "validation"])].to_numpy(dtype=int)
    groups = split.loc[development_index, "spatial_group"].astype(str).to_numpy()
    folds = list(GroupKFold(CV_SPLITS).split(development_index, groups=groups))
    rows: list[dict[str, Any]] = []

    for feature_set, (numeric, categorical) in feature_sets.items():
        X = integrated[numeric + categorical]
        available_count = len(numeric) + len(categorical)
        selection_counts = [count for count in [10, 15, 25] if count <= available_count]
        for candidate in candidate_models(numeric, categorical, xgb_class, selection_counts):
            for target, short in TARGETS:
                y = integrated[target].to_numpy(dtype=float)
                prediction = np.full(len(development_index), np.nan, dtype=float)
                for train_relative, validation_relative in folds:
                    train_index = development_index[train_relative]
                    validation_index = development_index[validation_relative]
                    fitted = clone(candidate.estimator).fit(X.iloc[train_index], y[train_index])
                    prediction[validation_relative] = np.asarray(
                        fitted.predict(X.iloc[validation_index])
                    ).ravel()
                pooled_r2 = float(r2_score(y[development_index], prediction))
                rmse_ratio = float(
                    math.sqrt(mean_squared_error(y[development_index], prediction))
                    / float(integrated[target].mean())
                )
                rows.append(
                    {
                        "target": target,
                        "target_short": short,
                        "feature_set": feature_set,
                        "candidate": candidate.name,
                        "family": candidate.family,
                        "numeric_feature_count": len(numeric),
                        "categorical_feature_count": len(categorical),
                        "development_spatial_group_cv_R2": pooled_r2,
                        "development_spatial_group_cv_RMSE_to_mean": rmse_ratio,
                        "promoted_to_locked_test": bool(
                            pooled_r2 >= PROMOTION_R2 and rmse_ratio < PROMOTION_RMSE_TO_MEAN
                        ),
                        "locked_test_target_used": False,
                        "receptor_metals_used_as_predictors": False,
                        "valid_for_environment_driver_inference": True,
                    }
                )

    detail = pd.DataFrame(rows)
    best = (
        detail.sort_values(
            ["target_short", "development_spatial_group_cv_R2"],
            ascending=[True, False],
        )
        .groupby("target_short", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    return detail, best


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in frame.iterrows():
        rendered: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.4f}")
            else:
                rendered.append(str(value).replace("|", "\\|"))
        rows.append("| " + " | ".join(rendered) + " |")
    return "\n".join(rows)


def main() -> None:
    for directory in [INTERMEDIATE_DIR, RESULT_DIR, QC_DIR, MODEL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    integrated, split, match_audit, provenance, gee_columns = integrate_tables()
    xgb_class, xgb_version = load_xgboost()
    detail, best = benchmark(integrated, split, xgb_class, gee_columns)

    write_csv(integrated, INTERMEDIATE_DIR / "整合建模数据_土壤地质土地利用_五源.csv")
    write_csv(match_audit, QC_DIR / "新增土壤地质土地利用_样点匹配审计.csv")
    write_csv(provenance, QC_DIR / "整合建模数据_变量来源与角色.csv")
    write_csv(detail, RESULT_DIR / "整合变量与XGBoost_开发集空间交叉验证明细.csv")
    write_csv(best, RESULT_DIR / "整合变量与XGBoost_开发集最优结果.csv")

    promoted_count = int(best["promoted_to_locked_test"].sum())
    report_lines = [
        "# 土壤地质土地利用整合与 XGBoost 开发集报告",
        "",
        "## 结论",
        "",
        f"Light-data、土壤地质、土地利用和GEE四份数据已按 Sample_ID 一对一整合，共 {len(integrated)} 个有五源目标的样点、{len(gee_columns)} 个GEE协变量。XGBoost 版本：{xgb_version}。",
        f"达到预设锁定测试晋级线（开发集空间五折 R2 >= {PROMOTION_R2:.2f} 且 RMSE/均值 < {PROMOTION_RMSE_TO_MEAN:.2f}）的来源为 {promoted_count}/5。",
        "若晋级数为0，本程序不会用锁定测试目标继续筛选模型、变量或随机种子。",
        "",
        "## 各源最优开发集结果",
        "",
        markdown_table(
            best[
                [
                    "target_short",
                    "feature_set",
                    "candidate",
                    "development_spatial_group_cv_R2",
                    "development_spatial_group_cv_RMSE_to_mean",
                    "promoted_to_locked_test",
                ]
            ]
        ),
        "",
        "## 数据边界",
        "",
        "- 三份辅助表中的105个目标样点全部匹配，坐标最大差异为0，且没有重复Sample_ID。",
        "- 两份新增表另有50个无五源贡献标签样点，未伪装成实测标签并入本次监督训练。",
        "- As/Cd/Cr/Cu/Hg/Ni/Pb/Zn仍被明确排除，避免APCS-MLR循环泄露。",
        "- GEE变量包括2018–2023多时相Sentinel-2、Dynamic World、ERA5-Land、VIIRS夜间灯光、JRC地表水与SRTM地形方向。",
        "- 有机质是SOC的确定性换算、部分地质字段为常量或重复编码，因此保留在整合表中但不作为模型自变量。",
        "- 锁定测试集仅在开发集候选满足晋级线后才允许验收。",
    ]
    (RESULT_DIR / "整合变量与XGBoost_开发集报告.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    metadata = {
        "random_state": RANDOM_STATE,
        "cv": "GroupKFold by existing spatial_group on train+validation only",
        "development_n": int(split["split"].isin(["train", "validation"]).sum()),
        "locked_test_n": int(split["split"].eq("test").sum()),
        "xgboost_version": xgb_version,
        "system_numpy_version": np.__version__,
        "system_scipy_version": scipy.__version__,
        "promoted_source_count": promoted_count,
    }
    (RESULT_DIR / "整合变量与XGBoost_运行元数据.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(RESULT_DIR / "整合变量与XGBoost_开发集报告.md")


if __name__ == "__main__":
    main()
