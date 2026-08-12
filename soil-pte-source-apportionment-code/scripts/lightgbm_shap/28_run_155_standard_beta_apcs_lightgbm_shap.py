# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable

import lightgbm
import numpy as np
import pandas as pd
import shap
import sklearn


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = PROJECT_DIR.parent
INPUT_DIR = PROJECT_DIR / "输入文件"

PIPELINE_PATH = SCRIPT_DIR / "17_mechanism_first_lightgbm_shap.py"
ORIGINAL_BASE_PATH = INPUT_DIR / "Light-data-155.csv"
FULL_INPUT_PATH = INPUT_DIR / "LightGBM_155点_完整环境协变量_标准Beta_APCS源贡献.csv"
CONTRIBUTION_PATH = (
    WORKSPACE_DIR
    / "02_APCS-MLR"
    / "APCS_MLR源解析实验"
    / "输出文件"
    / "固定105点Huber模型_标准Beta_APCS贡献"
    / "全155点_标准Beta_APCS源贡献.csv"
)
CORRECTED_BASE_PATH = INPUT_DIR / "Light-data-155_标准Beta_APCS.csv"

RUN_ROOT = PROJECT_DIR / "输出文件" / "标准Beta_APCS_155点机制主线"
RESULT_DIR = RUN_ROOT / "模型结果"
QC_DIR = RUN_ROOT / "质量控制"
MODEL_DIR = RUN_ROOT / "模型文件"
RUN_AUDIT_PATH = QC_DIR / "标准Beta_APCS_155点运行输入核验.json"
REPORT_PATH = RESULT_DIR / "机制主线_SOM_APCS_LightGBM_SHAP_机制解析报告.md"

TARGET_COLUMNS = [
    "Cd_F1_conc",
    "Hg_F2_conc",
    "Ni_F3_conc",
    "Cr_F4_conc",
    "Pb_F5_conc",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def validate_unique_ids(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "Sample_ID" not in frame.columns:
        raise ValueError(f"{label} is missing Sample_ID")
    result = frame.copy()
    result["Sample_ID"] = result["Sample_ID"].astype(str).str.strip()
    if result["Sample_ID"].duplicated().any():
        raise ValueError(f"{label} contains duplicate Sample_ID values")
    return result


def build_corrected_base() -> dict[str, Any]:
    original = validate_unique_ids(read_csv(ORIGINAL_BASE_PATH), "original 155-point base")
    contribution = validate_unique_ids(read_csv(CONTRIBUTION_PATH), "correct contribution table")
    full_input = validate_unique_ids(read_csv(FULL_INPUT_PATH), "full integrated input")

    if len(original) != 155 or len(contribution) != 155 or len(full_input) != 155:
        raise ValueError("All 155-point inputs must contain exactly 155 rows")
    if not (
        set(original["Sample_ID"])
        == set(contribution["Sample_ID"])
        == set(full_input["Sample_ID"])
    ):
        raise ValueError("The 155-point Sample_ID sets do not match")

    corrected = original.drop(columns=TARGET_COLUMNS).merge(
        contribution[["Sample_ID", *TARGET_COLUMNS]],
        on="Sample_ID",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    corrected = corrected[[*original.columns]]
    if corrected[TARGET_COLUMNS].isna().any().any():
        raise ValueError("Corrected base contains missing target values")

    full_check = corrected[["Sample_ID", "Longitude", "Latitude", *TARGET_COLUMNS]].merge(
        full_input[["Sample_ID", "Longitude", "Latitude", *TARGET_COLUMNS]],
        on="Sample_ID",
        validate="one_to_one",
        suffixes=("_base", "_full"),
    )
    coordinate_max_error = max(
        float(
            (full_check[f"{column}_base"] - full_check[f"{column}_full"])
            .abs()
            .max()
        )
        for column in ["Longitude", "Latitude"]
    )
    target_max_error = max(
        float(
            (full_check[f"{column}_base"] - full_check[f"{column}_full"])
            .abs()
            .max()
        )
        for column in TARGET_COLUMNS
    )
    if coordinate_max_error > 1e-12 or target_max_error > 1e-12:
        raise ValueError(
            f"Corrected base does not match the full input: coordinate={coordinate_max_error}, "
            f"target={target_max_error}"
        )

    corrected.to_csv(CORRECTED_BASE_PATH, index=False, encoding="utf-8")
    roundtrip = read_csv(CORRECTED_BASE_PATH)
    roundtrip_target_max_error = float(
        np.max(
            np.abs(
                roundtrip[TARGET_COLUMNS].to_numpy(dtype=float)
                - corrected[TARGET_COLUMNS].to_numpy(dtype=float)
            )
        )
    )
    if roundtrip_target_max_error > 1e-12:
        raise ValueError(f"Corrected base round-trip error: {roundtrip_target_max_error}")

    return {
        "sample_n": len(corrected),
        "unique_sample_id_n": int(corrected["Sample_ID"].nunique()),
        "coordinate_max_error_vs_full_input": coordinate_max_error,
        "target_max_error_vs_full_input": target_max_error,
        "roundtrip_target_max_error": roundtrip_target_max_error,
        "target_columns": TARGET_COLUMNS,
    }


def load_pipeline_module():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    spec = importlib.util.spec_from_file_location("standard_beta_apcs_mechanism", PIPELINE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def timed_stage(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        print(f"[START] {name}", flush=True)
        result = function(*args, **kwargs)
        print(f"[DONE] {name} elapsed_seconds={time.perf_counter() - started:.1f}", flush=True)
        return result

    return wrapped


def correct_report_method_description() -> None:
    stale_text = (
        "本轮使用155点质量守恒扩展目标：五因子方向固定为原105点稳健模型，50个原缺失样点投影到同一APCS空间，"
        "并在155点上进行正系数稳健回归；样点来源份额归一到实测浓度减局地背景。新增贡献属于模型重建值，"
        "必须与直接源示踪观测区分。"
    )
    corrected_text = (
        "本轮固定使用原105点APCS-MLR/Huber模型参数，不重新拟合APCS-MLR。新增50点沿用105点确定的预处理、"
        "PCA/Varimax载荷、APCS零点及Huber系数，并按 `Metal_Fj_conc_i = APCS_i,Fj × beta_Metal,Fj` 计算五源贡献；"
        "随后将原105点与新增50点合并为155点进入LightGBM+SHAP。来源贡献属于模型估计值，必须与直接源示踪观测区分。"
    )
    report = REPORT_PATH.read_text(encoding="utf-8")
    if stale_text not in report:
        raise ValueError("Generated report does not contain the expected stale method paragraph")
    REPORT_PATH.write_text(report.replace(stale_text, corrected_text), encoding="utf-8")


def main() -> None:
    run_started = time.perf_counter()
    for directory in [RESULT_DIR, QC_DIR, MODEL_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    audit = build_corrected_base()
    print(
        "[INPUT] "
        f"samples={audit['sample_n']} target_max_error={audit['target_max_error_vs_full_input']:.3e}",
        flush=True,
    )

    pipeline = load_pipeline_module()
    pipeline.BASE_155_FILE = CORRECTED_BASE_PATH
    pipeline.RESULT_DIR = RESULT_DIR
    pipeline.QC_DIR = QC_DIR
    pipeline.MODEL_DIR = MODEL_DIR

    for function_name, label in [
        ("select_on_development", "development spatial CV and model selection"),
        ("evaluate_fixed_test", "fixed spatial test evaluation"),
        ("cross_fitted_shap", "full-sample spatial OOF prediction and SHAP"),
        ("summarize_oof", "OOF metrics and SHAP summaries"),
        ("summarize_som_mechanisms", "SOM-stratified mechanism summaries"),
        ("physical_review", "source-direction and mechanism audit"),
    ]:
        setattr(pipeline, function_name, timed_stage(label, getattr(pipeline, function_name)))

    pipeline.main()
    correct_report_method_description()

    selected_path = RESULT_DIR / "机制主线_LightGBM开发集入选模型.csv"
    oof_metrics_path = RESULT_DIR / "机制主线_全样点空间折外指标.csv"
    shap_path = RESULT_DIR / "机制主线_空间折外SHAP长表.csv"
    integrity_path = QC_DIR / "机制主线_最终完整性审计.csv"
    for required_path in [selected_path, oof_metrics_path, shap_path, integrity_path]:
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    selected = read_csv(selected_path)
    oof_metrics = read_csv(oof_metrics_path)
    shap_long = read_csv(shap_path)
    integrity = read_csv(integrity_path)
    if len(selected) != 5 or len(oof_metrics) != 5 or len(integrity) != 5:
        raise ValueError("Expected exactly five source-level model result rows")
    if shap_long["target_short"].nunique() != 5:
        raise ValueError("SHAP output does not contain all five sources")
    if not integrity["all_10_core_features_retained"].astype(bool).all():
        raise ValueError("At least one source lost a mandatory core feature")
    if integrity["receptor_metal_predictor_count"].astype(int).sum() != 0:
        raise ValueError("Receptor-metal leakage was detected")
    if not integrity["OOF_prediction_sample_count"].astype(int).eq(155).all():
        raise ValueError("At least one source does not have 155 OOF predictions")

    audit.update(
        {
            "analysis_input_file": str(CORRECTED_BASE_PATH),
            "full_integrated_input_file": str(FULL_INPUT_PATH),
            "output_root": str(RUN_ROOT),
            "python": platform.python_version(),
            "lightgbm": lightgbm.__version__,
            "shap": shap.__version__,
            "sklearn": sklearn.__version__,
            "selected_model_n": len(selected),
            "source_metric_n": len(oof_metrics),
            "shap_row_n": len(shap_long),
            "shap_source_n": int(shap_long["target_short"].nunique()),
            "receptor_metal_predictor_count": int(
                integrity["receptor_metal_predictor_count"].astype(int).sum()
            ),
            "run_elapsed_seconds": time.perf_counter() - run_started,
        }
    )
    RUN_AUDIT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[COMPLETE] output={RUN_ROOT} elapsed_seconds={audit['run_elapsed_seconds']:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
