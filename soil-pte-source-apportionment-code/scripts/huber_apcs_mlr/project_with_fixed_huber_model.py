# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT_PATH = ROOT / "输入文件" / "APCS_MLR本轮工作输入数据.csv"
REFERENCE_SCORE_PATH = ROOT / "输出文件" / "表格结果" / "APCS因子得分结果.csv"
COEFFICIENT_PATH = (
    ROOT / "输出文件" / "模型类型区分_APCS_MLR" / "model_type_coefficients.csv"
)
REFERENCE_CONTRIBUTION_PATH = (
    ROOT / "输出文件" / "模型类型区分_APCS_MLR" / "model_type_contributions_wide.csv"
)
LEGACY_TARGET_PATH = (
    ROOT / "输出文件" / "表格结果" / "lightgbm_shap_y_source_concentration.csv"
)
OUTPUT_DIR = ROOT / "输出文件" / "固定105点Huber模型_标准Beta_APCS贡献"

N_FACTORS = 5
METALS = ["As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"]
OUTLIER_RULE = "rz_count<=0"
WINSOR_QUANTILE = 0.995
MODEL_KEY = "improved_huber"
TARGETS = [
    ("Cd", "F1", "Cd_F1_conc"),
    ("Hg", "F2", "Hg_F2_conc"),
    ("Ni", "F3", "Ni_F3_conc"),
    ("Cr", "F4", "Cr_F4_conc"),
    ("Pb", "F5", "Pb_F5_conc"),
]
TARGET_COLUMNS = [column for _, _, column in TARGETS]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def selected_flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def select_rows(values: pd.DataFrame, rule: str) -> pd.Series:
    median = values.median(axis=0)
    mad = (values - median).abs().median(axis=0).replace(0, np.nan)
    robust_z = 0.6745 * (values - median) / mad
    if rule.startswith("rz_count<="):
        threshold = int(rule.split("<=")[1])
        return robust_z.abs().gt(3.5).sum(axis=1) <= threshold
    raise ValueError(f"Unsupported reference-sample rule: {rule}")


def varimax(
    phi: np.ndarray,
    gamma: float = 1.0,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = phi.shape
    rotation = np.eye(cols)
    old_sum = 0.0
    for _ in range(max_iter):
        loadings = phi @ rotation
        u_matrix, singular_values, vh_matrix = np.linalg.svd(
            phi.T
            @ (
                loadings**3
                - (gamma / rows)
                * loadings
                @ np.diag(np.diag(loadings.T @ loadings))
            )
        )
        rotation = u_matrix @ vh_matrix
        new_sum = float(np.sum(singular_values))
        if old_sum and new_sum / old_sum < 1.0 + tol:
            break
        old_sum = new_sum
    return phi @ rotation, rotation


def reconstruct_fixed_factor_basis(
    raw_all: pd.DataFrame, reference_mask: pd.Series
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series]:
    reference_raw = raw_all.loc[reference_mask].copy()
    lower = reference_raw.quantile(1.0 - WINSOR_QUANTILE)
    upper = reference_raw.quantile(WINSOR_QUANTILE)
    reference_capped = reference_raw.clip(lower=lower, upper=upper, axis=1)
    all_capped = raw_all.clip(lower=lower, upper=upper, axis=1)

    reference_array = reference_capped.to_numpy(dtype=float)
    means = reference_array.mean(axis=0)
    stds = reference_array.std(axis=0, ddof=1)
    reference_z = (reference_array - means) / stds

    correlation = np.corrcoef(reference_z, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    raw_loadings = eigenvectors[:, :N_FACTORS] * np.sqrt(eigenvalues[:N_FACTORS])
    _, rotation = varimax(raw_loadings)
    score_vectors = eigenvectors[:, :N_FACTORS] @ rotation

    reference_fs = reference_z @ score_vectors
    zero_z = (np.zeros(len(METALS)) - means) / stds
    zero_fs = zero_z @ score_vectors
    reference_apcs = reference_fs - zero_fs

    for factor_index in range(N_FACTORS):
        if np.nanmedian(reference_apcs[:, factor_index]) < 0:
            score_vectors[:, factor_index] *= -1

    all_array = all_capped.to_numpy(dtype=float)
    all_z = (all_array - means) / stds
    all_fs = all_z @ score_vectors
    zero_fs = zero_z @ score_vectors
    all_apcs = all_fs - zero_fs
    return all_apcs, score_vectors, lower, upper


def fixed_huber_beta_apcs_contributions(
    apcs_all: np.ndarray,
    coefficients: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    apcs_positive = np.clip(apcs_all, 0.0, None)
    factors = [f"F{index}" for index in range(1, N_FACTORS + 1)]
    factor_index = {factor: index for index, factor in enumerate(factors)}

    huber_coefficients = coefficients.loc[
        coefficients["model_key"].eq(MODEL_KEY) & selected_flag(coefficients["selected"])
    ].copy()
    target_data: dict[str, np.ndarray] = {}
    model_scale_terms: dict[tuple[str, str], np.ndarray] = {}
    for metal, target_factor, output_column in TARGETS:
        metal_coefficients = huber_coefficients.loc[huber_coefficients["metal"].eq(metal)].copy()
        if metal_coefficients.empty:
            raise ValueError(f"No selected Huber coefficient found for {metal}")

        q_by_factor: dict[str, np.ndarray] = {}
        for row in metal_coefficients.itertuples(index=False):
            factor = str(row.factor)
            beta = float(row.beta_model_scale)
            q_by_factor[factor] = apcs_positive[:, factor_index[factor]] * beta
            model_scale_terms[(metal, factor)] = q_by_factor[factor]

        if target_factor not in q_by_factor:
            raise ValueError(f"No selected Huber coefficient found for {metal}-{target_factor}")

        target_q = q_by_factor[target_factor]
        target_data[output_column] = target_q

    return pd.DataFrame(target_data), model_scale_terms


def maximum_reference_apcs_error(
    sample_ids: pd.Series,
    reference_mask: pd.Series,
    apcs_all: np.ndarray,
) -> float:
    calculated = pd.DataFrame(
        apcs_all[reference_mask.to_numpy()],
        columns=[f"APCS_F{index}" for index in range(1, N_FACTORS + 1)],
    )
    calculated.insert(0, "Sample_ID", sample_ids.loc[reference_mask].to_numpy())
    expected = read_csv(REFERENCE_SCORE_PATH)[calculated.columns]
    comparison = expected.merge(calculated, on="Sample_ID", suffixes=("_expected", "_calculated"), validate="one_to_one")
    errors = []
    for factor_index in range(1, N_FACTORS + 1):
        expected_column = f"APCS_F{factor_index}_expected"
        calculated_column = f"APCS_F{factor_index}_calculated"
        errors.append(np.abs(comparison[expected_column] - comparison[calculated_column]).max())
    return float(np.max(errors))


def maximum_reference_huber_term_error(
    sample_ids: pd.Series,
    reference_mask: pd.Series,
    model_scale_terms: dict[tuple[str, str], np.ndarray],
) -> float:
    expected = read_csv(REFERENCE_CONTRIBUTION_PATH)
    expected = expected.loc[expected["model_key"].eq(MODEL_KEY)].copy()
    errors = []
    reference_ids = sample_ids.loc[reference_mask].to_numpy()
    for metal, factor, _ in TARGETS:
        calculated = pd.DataFrame(
            {
                "Sample_ID": reference_ids,
                "calculated": model_scale_terms[(metal, factor)][reference_mask.to_numpy()],
            }
        )
        expected_term = expected.loc[expected["metal"].eq(metal), ["Sample_ID", factor]].rename(
            columns={factor: "expected"}
        )
        comparison = expected_term.merge(calculated, on="Sample_ID", validate="one_to_one")
        errors.append(np.abs(comparison["expected"] - comparison["calculated"]).max())
    return float(np.max(errors))


def legacy_target_differences(
    sample_ids: pd.Series,
    reference_mask: pd.Series,
    calculated_targets: pd.DataFrame,
) -> pd.DataFrame:
    legacy = read_csv(LEGACY_TARGET_PATH)
    calculated = calculated_targets.loc[reference_mask].copy()
    calculated.insert(0, "Sample_ID", sample_ids.loc[reference_mask].to_numpy())
    comparison = legacy.merge(calculated, on="Sample_ID", suffixes=("_legacy", "_fixed_huber"), validate="one_to_one")
    rows = []
    for column in TARGET_COLUMNS:
        difference = np.abs(comparison[f"{column}_legacy"] - comparison[f"{column}_fixed_huber"])
        rows.append(
            {
                "target": column,
                "legacy_max_abs_difference": float(difference.max()),
                "legacy_mean_abs_difference": float(difference.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    source = read_csv(INPUT_PATH)
    source["Sample_ID"] = source["Sample_ID"].astype(str).str.strip()
    if source["Sample_ID"].duplicated().any():
        raise ValueError("Duplicate Sample_ID values found in the 155-sample input")

    raw_all = source[METALS].apply(pd.to_numeric, errors="coerce")
    if raw_all.isna().any().any():
        raw_all = raw_all.apply(lambda series: series.fillna(series.mean()), axis=0)

    reference_mask = select_rows(raw_all, OUTLIER_RULE)
    if int(reference_mask.sum()) != 105 or int((~reference_mask).sum()) != 50:
        raise ValueError(
            f"Expected 105 reference samples and 50 projected samples, got "
            f"{int(reference_mask.sum())} and {int((~reference_mask).sum())}"
        )

    apcs_all, _, lower, upper = reconstruct_fixed_factor_basis(raw_all, reference_mask)
    coefficients = read_csv(COEFFICIENT_PATH)
    targets, model_scale_terms = fixed_huber_beta_apcs_contributions(apcs_all, coefficients)

    full_output = pd.concat([source[["Sample_ID"]].reset_index(drop=True), targets], axis=1)
    projected_output = full_output.loc[~reference_mask.to_numpy()].copy()

    if full_output[TARGET_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in the calculated beta-APCS contributions")
    if (full_output[TARGET_COLUMNS] < -1e-12).any().any():
        raise ValueError("Negative beta-APCS contribution found")

    reference_apcs_error = maximum_reference_apcs_error(source["Sample_ID"], reference_mask, apcs_all)
    reference_huber_term_error = maximum_reference_huber_term_error(
        source["Sample_ID"], reference_mask, model_scale_terms
    )
    if reference_apcs_error > 1e-10:
        raise ValueError(f"Reference APCS reproduction error is too large: {reference_apcs_error}")
    if reference_huber_term_error > 1e-10:
        raise ValueError(f"Reference Huber term reproduction error is too large: {reference_huber_term_error}")

    legacy_differences = legacy_target_differences(source["Sample_ID"], reference_mask, targets)
    parameter_rows = []
    for metal in METALS:
        parameter_rows.append(
            {
                "metal": metal,
                "reference_winsor_lower": float(lower[metal]),
                "reference_winsor_upper": float(upper[metal]),
            }
        )

    audit = pd.DataFrame(
        [
            {"check": "all_sample_count", "value": len(full_output)},
            {"check": "reference_105_count", "value": int(reference_mask.sum())},
            {"check": "projected_50_count", "value": int((~reference_mask).sum())},
            {"check": "duplicate_sample_id_count", "value": int(full_output["Sample_ID"].duplicated().sum())},
            {"check": "target_missing_count", "value": int(full_output[TARGET_COLUMNS].isna().sum().sum())},
            {"check": "target_negative_count", "value": int((full_output[TARGET_COLUMNS] < 0).sum().sum())},
            {"check": "reference_apcs_max_abs_error", "value": reference_apcs_error},
            {"check": "reference_huber_modelscale_term_max_abs_error", "value": reference_huber_term_error},
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    projected_path = OUTPUT_DIR / "新增50点_标准Beta_APCS源贡献.csv"
    full_path = OUTPUT_DIR / "全155点_标准Beta_APCS源贡献.csv"
    audit_path = OUTPUT_DIR / "固定105点模型_投影核查.csv"
    parameter_path = OUTPUT_DIR / "固定105点_winsor边界.csv"
    legacy_difference_path = OUTPUT_DIR / "旧105点目标表_与Huber换算差异核查.csv"

    projected_output.to_csv(projected_path, index=False, encoding="utf-8")
    full_output.to_csv(full_path, index=False, encoding="utf-8")
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(parameter_rows).to_csv(parameter_path, index=False, encoding="utf-8-sig")
    legacy_differences.to_csv(legacy_difference_path, index=False, encoding="utf-8-sig")

    print(f"reference_samples={int(reference_mask.sum())}")
    print(f"projected_samples={int((~reference_mask).sum())}")
    print(f"reference_apcs_max_abs_error={reference_apcs_error:.3e}")
    print(f"reference_huber_modelscale_term_max_abs_error={reference_huber_term_error:.3e}")
    print(legacy_differences.to_string(index=False))
    print(f"projected_output={projected_path}")
    print(f"full_output={full_path}")


if __name__ == "__main__":
    main()
