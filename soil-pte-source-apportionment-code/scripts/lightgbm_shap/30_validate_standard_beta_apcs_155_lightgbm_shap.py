# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RUN_ROOT = PROJECT_DIR / "输出文件" / "标准Beta_APCS_155点机制主线"
RESULT_DIR = RUN_ROOT / "模型结果"
QC_DIR = RUN_ROOT / "质量控制"
MODEL_DIR = RUN_ROOT / "模型文件"
FIGURE_DIR = RUN_ROOT / "图件"
FULL_INPUT_PATH = (
    PROJECT_DIR / "输入文件" / "LightGBM_155点_完整环境协变量_标准Beta_APCS源贡献.csv"
)
OUTPUT_PATH = QC_DIR / "标准Beta_APCS_155点LightGBM_SHAP最终验收.csv"

TARGET_MAP = {
    "F1": "Cd_F1_conc",
    "F2": "Hg_F2_conc",
    "F3": "Ni_F3_conc",
    "F4": "Cr_F4_conc",
    "F5": "Pb_F5_conc",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> None:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    full_input = read_csv(FULL_INPUT_PATH)
    selected = read_csv(RESULT_DIR / "机制主线_LightGBM开发集入选模型.csv")
    fixed_test = read_csv(RESULT_DIR / "机制主线_严格外部模型固定测试指标.csv")
    oof = read_csv(RESULT_DIR / "机制主线_全样点空间折外预测.csv")
    oof_metrics = read_csv(RESULT_DIR / "机制主线_全样点空间折外指标.csv")
    shap_long = read_csv(RESULT_DIR / "机制主线_空间折外SHAP长表.csv")
    shap_global = read_csv(RESULT_DIR / "机制主线_空间折外SHAP全局重要性.csv")
    integrity = read_csv(QC_DIR / "机制主线_最终完整性审计.csv")
    report_text = (
        RESULT_DIR / "机制主线_SOM_APCS_LightGBM_SHAP_机制解析报告.md"
    ).read_text(encoding="utf-8")

    checks: list[dict[str, object]] = []

    def add(check: str, value: object, passed: bool, note: str = "") -> None:
        checks.append({"check": check, "value": value, "pass": passed, "note": note})

    add("full_input_rows", len(full_input), len(full_input) == 155)
    add("full_input_unique_ids", full_input["Sample_ID"].nunique(), full_input["Sample_ID"].nunique() == 155)
    add("selected_model_count", len(selected), len(selected) == 5)
    add("fixed_test_metric_count", len(fixed_test), len(fixed_test) == 5)
    add("oof_metric_count", len(oof_metrics), len(oof_metrics) == 5)
    add("oof_prediction_rows", len(oof), len(oof) == 775)
    add("shap_rows", len(shap_long), len(shap_long) > 0)
    add("global_shap_rows", len(shap_global), len(shap_global) > 0)

    target_errors = []
    for source, target in TARGET_MAP.items():
        source_oof = oof.loc[oof["target_short"].eq(source)].copy()
        source_check = source_oof.merge(
            full_input[["Sample_ID", target]],
            on="Sample_ID",
            how="left",
            validate="one_to_one",
        )
        error = float(np.max(np.abs(source_check["observed"] - source_check[target])))
        target_errors.append(error)
        add(
            f"{source}_oof_unique_samples",
            source_oof["Sample_ID"].nunique(),
            source_oof["Sample_ID"].nunique() == 155,
        )
        source_shap = shap_long.loc[shap_long["target_short"].eq(source)]
        add(
            f"{source}_shap_unique_samples",
            source_shap["Sample_ID"].nunique(),
            source_shap["Sample_ID"].nunique() == 155,
        )
    target_max_error = max(target_errors)
    add("oof_observed_target_max_error", target_max_error, target_max_error <= 1e-12)

    finite_prediction = bool(
        np.isfinite(oof[["observed", "predicted", "residual"]].to_numpy(dtype=float)).all()
    )
    finite_shap = bool(
        np.isfinite(shap_long[["transformed_feature_value", "SHAP_value"]].to_numpy(dtype=float)).all()
    )
    finite_importance = bool(
        np.isfinite(
            shap_global[
                ["mean_abs_OOF_SHAP", "bootstrap_CI025", "bootstrap_CI975"]
            ].to_numpy(dtype=float)
        ).all()
    )
    add("finite_oof_predictions", finite_prediction, finite_prediction)
    add("finite_shap_values", finite_shap, finite_shap)
    add("finite_shap_importance", finite_importance, finite_importance)
    add(
        "all_core_features_retained",
        bool(integrity["all_10_core_features_retained"].astype(bool).all()),
        bool(integrity["all_10_core_features_retained"].astype(bool).all()),
    )
    leakage_count = int(integrity["receptor_metal_predictor_count"].astype(int).sum())
    som_predictor_count = int(integrity["SOM_or_BMU_predictor_count"].astype(int).sum())
    add("receptor_metal_predictor_count", leakage_count, leakage_count == 0)
    add("som_or_bmu_predictor_count", som_predictor_count, som_predictor_count == 0)

    model_count = 0
    for model_path in sorted(MODEL_DIR.glob("*.joblib")):
        loaded = joblib.load(model_path)
        if loaded.get("target_short") in TARGET_MAP and "model" in loaded:
            model_count += 1
    add("loadable_model_count", model_count, model_count == 5)

    formula_present = "Metal_Fj_conc_i = APCS_i,Fj × beta_Metal,Fj" in report_text
    stale_method_present = any(
        phrase in report_text
        for phrase in ["质量守恒扩展目标", "正系数稳健回归", "份额归一到实测浓度"]
    )
    add("report_contains_standard_formula", formula_present, formula_present)
    add("report_contains_stale_refit_method", stale_method_present, not stale_method_present)

    figure_files = [
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.png",
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.svg",
        FIGURE_DIR / "图1_五来源空间OOF观测值与预测值.pdf",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.png",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.svg",
        FIGURE_DIR / "图2_五来源空间OOF_SHAP全局重要性.pdf",
    ]
    valid_figure_count = sum(path.exists() and path.stat().st_size >= 5_000 for path in figure_files)
    editable_svg_count = sum(
        path.exists() and "<text" in path.read_text(encoding="utf-8")
        for path in figure_files
        if path.suffix == ".svg"
    )
    add("valid_figure_export_count", valid_figure_count, valid_figure_count == 6)
    add("editable_svg_count", editable_svg_count, editable_svg_count == 2)

    result = pd.DataFrame(checks)
    QC_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    if not result["pass"].astype(bool).all():
        failures = result.loc[~result["pass"].astype(bool), "check"].tolist()
        raise ValueError(f"Final validation failed: {failures}")
    print(f"checks={len(result)}")
    print(f"passed={int(result['pass'].astype(bool).sum())}")
    print(f"output={OUTPUT_PATH}")


if __name__ == "__main__":
    main()
