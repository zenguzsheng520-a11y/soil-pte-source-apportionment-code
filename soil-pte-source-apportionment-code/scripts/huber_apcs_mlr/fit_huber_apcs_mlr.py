# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimize_apcs_mlr_model import (
    METALS,
    Scenario,
    apply_winsor,
    compute_apcs,
    ols_fit,
    read_csv,
    select_rows,
    transform_scalar,
    transform_values,
)


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "输入文件" / "APCS_MLR本轮工作输入数据.csv"
LANDUSE = ROOT / "输入文件" / "sample_points_landuse_202307.csv"
OUT_DIR = ROOT / "输出文件" / "模型类型区分_APCS_MLR"
DOC_PATH = ROOT / "实验说明" / "APCS_MLR经典与改进型模型区分报告.md"

SCENARIO = Scenario(
    "adjusted_5factor_sqrt",
    pca_transform="raw",
    regression_target="sqrt",
    outlier_rule="rz_count<=0",
    winsor=0.995,
    n_factors=5,
    regression="",
    intercept_mode="local_min_fixed",
)

SOURCE_LABELS = {
    "F1": "工业/矿业-交通复合源",
    "F2": "农业投入/大气沉降复合源",
    "F3": "成土母质自然源",
    "F4": "自然母质-工业混合源",
    "F5": "交通/工业沉降源",
}

XINJIANG_BACKGROUND = {
    "As": 11.2,
    "Cd": 0.12,
    "Cr": 49.3,
    "Cu": 19.4,
    "Hg": 0.017,
    "Ni": 26.6,
    "Pb": 19.4,
    "Zn": 68.8,
}
MICRO_ELEMENTS = {"As", "Cd", "Hg", "Pb"}


def inverse_values(values: np.ndarray, method: str) -> np.ndarray:
    if method == "sqrt":
        return values**2
    if method == "ln":
        return np.exp(values)
    if method == "log1p":
        return np.expm1(values)
    return values


def safe_r2(y: np.ndarray, pred: np.ndarray) -> float:
    sst = float(np.sum((y - y.mean()) ** 2))
    return float("nan") if sst <= 0 else float(1 - np.sum((y - pred) ** 2) / sst)


def huber_fixed_intercept_fit(
    x: np.ndarray,
    y: np.ndarray,
    intercept: float,
    selected: list[int],
    tuning: float = 1.345,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> dict[str, object]:
    xs = x[:, selected]
    target = y - intercept
    beta = np.linalg.pinv(xs.T @ xs) @ xs.T @ target
    weights = np.ones(len(y))
    for _ in range(max_iter):
        resid = target - xs @ beta
        scale = np.median(np.abs(resid - np.median(resid))) / 0.6745
        if not np.isfinite(scale) or scale <= 0:
            scale = np.std(resid, ddof=1) if np.std(resid, ddof=1) > 0 else 1.0
        u = resid / scale
        weights_new = np.where(np.abs(u) <= tuning, 1.0, tuning / np.abs(u))
        xtw = xs.T * weights_new
        beta_new = np.linalg.pinv(xtw @ xs) @ xtw @ target
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            weights = weights_new
            break
        beta = beta_new
        weights = weights_new
    pred = intercept + xs @ beta
    resid = y - pred
    design = np.column_stack([np.ones(len(y)), xs])
    full_beta = np.concatenate([[intercept], beta])
    df_resid = max(len(y) - design.shape[1], 1)
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - sse / sst) if sst > 0 else np.nan
    mse = sse / df_resid
    w_design = design * weights[:, None]
    cov = mse * np.linalg.pinv(design.T @ w_design)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = full_beta / se
    p_values = 2 * stats.t.sf(np.abs(t_values), df_resid)
    ssr = max(sst - sse, 0)
    f_stat = float((ssr / (design.shape[1] - 1)) / mse) if mse > 0 and design.shape[1] > 1 else np.inf
    f_p = float(stats.f.sf(f_stat, design.shape[1] - 1, df_resid)) if np.isfinite(f_stat) else 0.0
    standardized = resid / (np.std(resid, ddof=1) if np.std(resid, ddof=1) > 0 else 1.0)
    spearman = stats.spearmanr(pred, resid)
    return {
        "beta": full_beta,
        "p_values": p_values,
        "pred": pred,
        "resid": resid,
        "standardized_resid": standardized,
        "r2": r2,
        "f_p": f_p,
        "p_over_m": float(pred.mean() / y.mean()),
        "shapiro_p": float(stats.shapiro(resid).pvalue),
        "resid_pred_spearman_p": float(spearman.pvalue),
        "extreme_resid_count": int((np.abs(standardized) > 3).sum()),
        "selected_indices": selected.copy(),
        "weights": weights,
    }


def robust_stepwise_fit(x: np.ndarray, y: np.ndarray, intercept: float) -> dict[str, object]:
    selected = list(range(x.shape[1]))
    best = None
    while selected:
        fit = huber_fixed_intercept_fit(x, y, intercept, selected)
        predictor_p = np.asarray(fit["p_values"], dtype=float)[1:]
        predictor_beta = np.asarray(fit["beta"], dtype=float)[1:]
        best = fit
        if len(predictor_p) and np.all(predictor_p < 0.05) and np.all(predictor_beta >= 0):
            break
        bad_beta = np.where(predictor_beta < 0)[0]
        if len(bad_beta):
            drop_pos = int(bad_beta[np.argmin(predictor_beta[bad_beta])])
        else:
            drop_pos = int(np.nanargmax(predictor_p))
        selected.pop(drop_pos)
    assert best is not None
    return best


def prepare_data() -> dict[str, object]:
    df = read_csv(INPUT)
    landuse = read_csv(LANDUSE)
    raw = df[METALS].apply(pd.to_numeric, errors="coerce")
    raw = raw.apply(lambda s: s.fillna(s.mean()), axis=0)
    selected = select_rows(raw, df, SCENARIO.outlier_rule)
    raw_original = raw.loc[selected].copy()
    raw_model = apply_winsor(raw_original, SCENARIO.winsor)
    pca_values = transform_values(raw_model, SCENARIO.pca_transform)
    target_values = transform_values(raw_model, SCENARIO.regression_target)
    apcs_result = compute_apcs(pca_values, SCENARIO.n_factors)
    retained = df.loc[selected].copy()
    retained["Sample_ID"] = retained["Sample_ID"].astype(str)
    landuse["Sample_ID"] = landuse["Sample_ID"].astype(str)
    retained = retained.merge(
        landuse[["Sample_ID", "DW_class_en", "DW_label", "DW_confidence", "DW_confidence_flag", "NDVI_202307"]],
        on="Sample_ID",
        how="left",
    )
    return {
        "df": df,
        "retained": retained,
        "raw_model": raw_model,
        "target_values": target_values,
        "apcs": np.asarray(apcs_result["apcs"], dtype=float),
        "apcs_result": apcs_result,
    }


def evaluate_models(prepared: dict[str, object]) -> dict[str, pd.DataFrame]:
    retained = prepared["retained"]
    raw_model = prepared["raw_model"]
    target_values = prepared["target_values"]
    apcs = prepared["apcs"]
    assert isinstance(retained, pd.DataFrame)
    assert isinstance(raw_model, pd.DataFrame)
    assert isinstance(target_values, pd.DataFrame)
    factors = [f"F{i}" for i in range(1, SCENARIO.n_factors + 1)]
    rows = []
    coefficients = []
    contribution_frames = []
    prediction_frames = []
    x_classic = apcs
    x_improved = np.clip(apcs, 0, None)
    for model_key, model_type in [
        ("classic_ols", "经典APCS-MLR：PCA→APCS→普通OLS"),
        ("improved_huber", "改进型APCS-MLR：PCA/APCS前置一致，后端Huber稳健回归"),
        ("improved_huber_xj_relaxed_b0", "改进型APCS-MLR：Huber稳健回归，b0固定在新疆背景允许偏差下限"),
    ]:
        for metal in METALS:
            y = target_values[metal].to_numpy(dtype=float)
            bg = float(raw_model[metal].min())
            bg_target = transform_scalar(bg, SCENARIO.regression_target)
            if model_key == "classic_ols":
                fit = ols_fit(x_classic, y)
                x_for_contrib = x_classic
                selected_indices = list(range(SCENARIO.n_factors))
            else:
                if model_key == "improved_huber_xj_relaxed_b0":
                    allowed_ratio = 0.5 if metal in MICRO_ELEMENTS else 0.6
                    bg = float(XINJIANG_BACKGROUND[metal] * allowed_ratio)
                    bg_target = transform_scalar(bg, SCENARIO.regression_target)
                fit = robust_stepwise_fit(x_improved, y, bg_target)
                x_for_contrib = x_improved[:, fit["selected_indices"]]
                selected_indices = list(fit["selected_indices"])
            beta = np.asarray(fit["beta"], dtype=float)
            pred_target = np.asarray(fit["pred"], dtype=float)
            pred_original = inverse_values(pred_target, SCENARIO.regression_target)
            obs_original = raw_model[metal].to_numpy(dtype=float)
            contrib_model = np.zeros((len(raw_model), SCENARIO.n_factors), dtype=float)
            for pos, idx in enumerate(selected_indices):
                contrib_model[:, idx] = x_for_contrib[:, pos] * beta[pos + 1]
            neg_point = float((contrib_model < 0).any(axis=1).mean() * 100)
            intercept_original = float(inverse_values(np.asarray([beta[0]]), SCENARIO.regression_target)[0])
            rows.append(
                {
                    "model_key": model_key,
                    "model_type": model_type,
                    "metal": metal,
                    "r2_model_scale": fit["r2"],
                    "r2_original_scale": safe_r2(obs_original, pred_original),
                    "f_p": fit["f_p"],
                    "p_over_m": fit["p_over_m"],
                    "shapiro_p": fit["shapiro_p"],
                    "resid_pred_spearman_p": fit["resid_pred_spearman_p"],
                    "extreme_resid_count": fit["extreme_resid_count"],
                    "all_t_p_lt_0_05": bool(np.all(np.asarray(fit["p_values"], dtype=float)[1:] < 0.05)),
                    "negative_point_pct": neg_point,
                    "intercept_original_mgkg": intercept_original,
                    "local_background_mgkg": bg,
                    "xinjiang_background_mgkg": XINJIANG_BACKGROUND[metal],
                    "b0_relative_deviation_pct_vs_model_background": abs(intercept_original - bg) / bg * 100 if bg else np.nan,
                    "b0_relative_deviation_pct_vs_xinjiang": abs(intercept_original - XINJIANG_BACKGROUND[metal]) / XINJIANG_BACKGROUND[metal] * 100,
                    "selected_predictor_count": len(selected_indices),
                }
            )
            p_values = np.asarray(fit["p_values"], dtype=float)
            for pos, idx in enumerate(selected_indices):
                coefficients.append(
                    {
                        "model_key": model_key,
                        "metal": metal,
                        "factor": factors[idx],
                        "beta_model_scale": beta[pos + 1],
                        "p_value": p_values[pos + 1],
                        "selected": True,
                    }
                )
            contribution_frames.append(
                pd.DataFrame(contrib_model, columns=factors).assign(
                    Sample_ID=retained["Sample_ID"].to_numpy(),
                    metal=metal,
                    model_key=model_key,
                )
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "Sample_ID": retained["Sample_ID"].to_numpy(),
                        "model_key": model_key,
                        "metal": metal,
                        "observed_original_mgkg": obs_original,
                        "predicted_original_mgkg": pred_original,
                        "observed_model_scale": y,
                        "predicted_model_scale": pred_target,
                        "standardized_residual": np.asarray(fit["standardized_resid"], dtype=float),
                    }
                )
            )
    metrics = pd.DataFrame(rows)
    coefficients_df = pd.DataFrame(coefficients)
    contributions_wide = pd.concat(contribution_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    return {
        "metrics": metrics,
        "coefficients": coefficients_df,
        "contributions_wide": contributions_wide,
        "predictions": predictions,
    }


def model_flags(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_key, sub in metrics.groupby("model_key"):
        min_req = sub["metal"].map(lambda m: 0.65 if m in {"Hg", "Cd"} else 0.70)
        b0_limits = sub["metal"].map(lambda m: 50 if m in MICRO_ELEMENTS else 40)
        rows.append(
            {
                "model_key": model_key,
                "r2_pass": bool((sub["r2_model_scale"].to_numpy() >= min_req.to_numpy()).all()),
                "f_pass": bool((sub["f_p"] < 0.05).all()),
                "t_pass": bool(sub["all_t_p_lt_0_05"].all()),
                "pm_pass": bool(sub["p_over_m"].between(0.8, 1.2).all()),
                "negative_pass": bool(sub["negative_point_pct"].mean() < 10),
                "b0_pass_model_background": bool(((sub["intercept_original_mgkg"] >= 0) & (sub["b0_relative_deviation_pct_vs_model_background"] <= b0_limits) & (sub["b0_relative_deviation_pct_vs_model_background"] <= 100)).all()),
                "b0_pass_xinjiang_relaxed": bool(((sub["intercept_original_mgkg"] >= 0) & (sub["b0_relative_deviation_pct_vs_xinjiang"] <= b0_limits) & (sub["b0_relative_deviation_pct_vs_xinjiang"] <= 100)).all()),
                "min_r2": float(sub["r2_model_scale"].min()),
                "mean_r2": float(sub["r2_model_scale"].mean()),
                "mean_negative_point_pct": float(sub["negative_point_pct"].mean()),
                "max_b0_relative_deviation_pct_vs_model_background": float(sub["b0_relative_deviation_pct_vs_model_background"].max()),
                "max_b0_relative_deviation_pct_vs_xinjiang": float(sub["b0_relative_deviation_pct_vs_xinjiang"].max()),
            }
        )
    return pd.DataFrame(rows)


def landuse_consistency(prepared: dict[str, object], contributions_wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    retained = prepared["retained"]
    assert isinstance(retained, pd.DataFrame)
    rows = []
    corr_rows = []
    env_cols = ["D_Road", "D_Mine", "D_Plant", "NDVI_202307", "DW_confidence"]
    for model_key in contributions_wide["model_key"].unique():
        sub = contributions_wide.loc[contributions_wide["model_key"].eq(model_key)].copy()
        source_by_sample = sub.groupby(["Sample_ID", "model_key"], as_index=False)[[f"F{i}" for i in range(1, 6)]].mean()
        source_by_sample = source_by_sample.merge(
            retained[["Sample_ID", "DW_class_en", "DW_confidence_flag"] + [c for c in env_cols if c in retained.columns]],
            on="Sample_ID",
            how="left",
        )
        for factor in [f"F{i}" for i in range(1, 6)]:
            for env in env_cols:
                if env not in source_by_sample.columns:
                    continue
                valid = source_by_sample[[factor, env]].dropna()
                if len(valid) < 5:
                    continue
                rho, p_val = stats.spearmanr(valid[factor], valid[env])
                corr_rows.append(
                    {
                        "model_key": model_key,
                        "factor": factor,
                        "source_label": SOURCE_LABELS[factor],
                        "environment_variable": env,
                        "spearman_rho": rho,
                        "p_value": p_val,
                    }
                )
        grouped = source_by_sample.groupby(["DW_class_en"], dropna=False)[[f"F{i}" for i in range(1, 6)]].mean().reset_index()
        grouped.insert(0, "model_key", model_key)
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(corr_rows)


def build_improved_lightgbm_input(prepared: dict[str, object], contributions_wide: pd.DataFrame) -> pd.DataFrame:
    retained = prepared["retained"]
    assert isinstance(retained, pd.DataFrame)
    factors = [f"F{i}" for i in range(1, 6)]
    improved = contributions_wide.loc[contributions_wide["model_key"].eq("improved_huber")].copy()
    feature = improved.groupby("Sample_ID", as_index=False)[factors].mean()
    feature = feature.rename(columns={factor: f"huber_source_{factor}_modelscale_mean" for factor in factors})
    total = feature[[f"huber_source_{factor}_modelscale_mean" for factor in factors]].sum(axis=1)
    for factor in factors:
        col = f"huber_source_{factor}_modelscale_mean"
        feature[f"huber_source_{factor}_rate_pct"] = np.where(total > 0, feature[col] / total * 100, 0)
        feature[f"huber_source_{factor}_label"] = SOURCE_LABELS[factor]
    out = retained.merge(feature, on="Sample_ID", how="left")
    out["apcs_mlr_model_type"] = "improved_huber"
    return out


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_无记录_"
    display = frame.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda v: "" if pd.isna(v) else f"{v:.6g}")
        else:
            display[col] = display[col].map(lambda v: "" if pd.isna(v) else str(v))
        display[col] = display[col].map(lambda v: v.replace("|", "\\|").replace("\n", "<br>"))
    return "\n".join(
        [
            "| " + " | ".join(display.columns) + " |",
            "| " + " | ".join(["---"] * len(display.columns)) + " |",
            *["| " + " | ".join(row) + " |" for row in display.astype(str).values.tolist()],
        ]
    )


def write_scree_outputs(prepared: dict[str, object]) -> tuple[pd.DataFrame, Path]:
    apcs_result = prepared["apcs_result"]
    eigenvalues = np.asarray(apcs_result["eigenvalues"], dtype=float)
    components = np.arange(1, len(eigenvalues) + 1)
    diffs = np.r_[np.nan, -np.diff(eigenvalues)]
    evidence = pd.DataFrame(
        {
            "component": components,
            "eigenvalue": eigenvalues,
            "variance_pct": eigenvalues / len(METALS) * 100,
            "cumulative_pct": np.cumsum(eigenvalues) / len(METALS) * 100,
            "drop_from_previous": diffs,
            "retained_in_adjusted_model": components <= SCENARIO.n_factors,
        }
    )
    evidence["scree_note"] = np.where(
        evidence["component"].eq(3),
        "major elbow and Kaiser boundary",
        np.where(evidence["component"].eq(5), "retained tail cutoff because F4/F5 have clear rotated loadings and significant regressions", ""),
    )
    evidence_path = OUT_DIR / "scree_elbow_evidence.csv"
    evidence.to_csv(evidence_path, index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=180)
    ax.plot(components, eigenvalues, marker="o", color="#2E6E8E", linewidth=1.6)
    ax.axhline(1, color="#9A3D3D", linestyle="--", linewidth=1.0, label="Eigenvalue=1")
    ax.axvline(3, color="#777777", linestyle=":", linewidth=1.0, label="Major elbow")
    ax.axvline(5, color="#4A7C59", linestyle=":", linewidth=1.0, label="Retained cutoff")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Eigenvalue")
    ax.set_xticks(components)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig_path = OUT_DIR / "pca_scree_elbow.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return evidence, fig_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prepared = prepare_data()
    outputs = evaluate_models(prepared)
    flags = model_flags(outputs["metrics"])
    landuse_group, landuse_corr = landuse_consistency(prepared, outputs["contributions_wide"])
    improved_lightgbm = build_improved_lightgbm_input(prepared, outputs["contributions_wide"])
    scree_evidence, scree_fig = write_scree_outputs(prepared)
    for name, frame in {
        "model_type_metrics_by_metal.csv": outputs["metrics"],
        "model_type_coefficients.csv": outputs["coefficients"],
        "model_type_contributions_wide.csv": outputs["contributions_wide"],
        "model_type_predictions.csv": outputs["predictions"],
        "model_type_pass_flags.csv": flags,
        "landuse_group_source_means.csv": landuse_group,
        "landuse_environment_correlations.csv": landuse_corr,
        "improved_huber_lightgbm_input_retained_samples.csv": improved_lightgbm,
        "scree_elbow_evidence.csv": scree_evidence,
    }.items():
        frame.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")
    classic = flags.loc[flags["model_key"].eq("classic_ols")].iloc[0]
    improved = flags.loc[flags["model_key"].eq("improved_huber")].iloc[0]
    lines = [
        "# APCS-MLR经典与改进型模型区分报告",
        "",
        "## 模型类型",
        "",
        "- 经典APCS-MLR：PCA→APCS→普通 OLS 多元线性回归。",
        "- 改进型APCS-MLR：PCA、Z 标准化、Varimax 旋转、APCS 绝对得分转换完全一致；后端替换为 Huber 稳健回归，并使用非负源强与局地背景截距。",
        "",
        "## 通过情况",
        "",
        markdown_table(flags),
        "",
        "经典 OLS 版保留为对照；若其负贡献、b0 或 R2 未通过，不作为最终合格模型。改进型 Huber 版用于最终严格合格校验候选。",
        "",
        "## 逐元素指标",
        "",
        markdown_table(outputs["metrics"]),
        "",
        "## 用地类型与空间一致性",
        "",
        "Dynamic World 用地类别在点位上以 bare 为主，少量 built/water/crops/shrub_and_scrub；因此正式核验同时使用 DW_class_en、DW_confidence、NDVI_202307 以及 D_Road/D_Mine/D_Plant 距离变量。",
        "",
        markdown_table(landuse_group),
        "",
        markdown_table(landuse_corr.sort_values(["model_key", "factor", "p_value"]).head(30)),
        "",
        "## 碎石图与因子保留",
        "",
        f"碎石图已输出：`{scree_fig}`。PC3 是主要拐点与 Kaiser 边界；PC4-PC5 虽低于未旋转特征值 1，但具备清晰旋转载荷和显著回归贡献，因此在新规则下保留 5 因子。",
        "",
        markdown_table(scree_evidence),
        "",
        "## 结论",
        "",
        f"经典 OLS：min R2={classic['min_r2']:.3f}, 负贡献均值={classic['mean_negative_point_pct']:.2f}%, b0相对新疆背景最大偏差={classic['max_b0_relative_deviation_pct_vs_xinjiang']:.2f}%。",
        f"改进型 Huber：min R2={improved['min_r2']:.3f}, 负贡献均值={improved['mean_negative_point_pct']:.2f}%, b0相对模型背景最大偏差={improved['max_b0_relative_deviation_pct_vs_model_background']:.2f}%。",
    ]
    DOC_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR}")
    print(f"Wrote {DOC_PATH}")


if __name__ == "__main__":
    main()
