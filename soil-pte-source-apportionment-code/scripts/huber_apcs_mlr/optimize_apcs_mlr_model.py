# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "输入文件" / "APCS_MLR本轮工作输入数据.csv"
OUT_DIR = ROOT / "输出文件" / "模型优化搜索"
METALS = ["As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"]
BACKGROUND = {
    "As": 11.2,
    "Cd": 0.12,
    "Cr": 49.3,
    "Cu": 19.4,
    "Hg": 0.017,
    "Ni": 26.6,
    "Pb": 19.4,
    "Zn": 68.8,
}

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="An input array is constant")


@dataclass(frozen=True)
class Scenario:
    name: str
    pca_transform: str
    regression_target: str
    outlier_rule: str
    winsor: float | None
    n_factors: int
    regression: str
    intercept_mode: str


def read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(path)


def varimax(phi: np.ndarray, gamma: float = 1.0, max_iter: int = 100, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = phi.shape
    rotation = np.eye(cols)
    old_sum = 0.0
    for _ in range(max_iter):
        loadings = phi @ rotation
        u_mat, singular_values, vh_mat = np.linalg.svd(
            phi.T @ (loadings**3 - (gamma / rows) * loadings @ np.diag(np.diag(loadings.T @ loadings)))
        )
        rotation = u_mat @ vh_mat
        new_sum = float(np.sum(singular_values))
        if old_sum and new_sum / old_sum < 1.0 + tol:
            break
        old_sum = new_sum
    return phi @ rotation, rotation


def kmo_test(corr: np.ndarray) -> float:
    inv_corr = np.linalg.pinv(corr)
    partial = -inv_corr / np.sqrt(np.outer(np.diag(inv_corr), np.diag(inv_corr)))
    np.fill_diagonal(partial, 0.0)
    corr_off = corr.copy()
    np.fill_diagonal(corr_off, 0.0)
    corr_sq = corr_off**2
    partial_sq = partial**2
    return float(np.sum(corr_sq) / (np.sum(corr_sq) + np.sum(partial_sq)))


def bartlett_p(corr: np.ndarray, n: int) -> float:
    p = corr.shape[0]
    det_corr = max(float(np.linalg.det(corr)), np.finfo(float).tiny)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(det_corr)
    df = p * (p - 1) // 2
    return float(stats.chi2.sf(chi2, df))


def transform_values(values: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "raw":
        return values.copy()
    if method == "ln":
        return np.log(values)
    if method == "log1p":
        return np.log1p(values)
    if method == "sqrt":
        return np.sqrt(values)
    raise ValueError(method)


def transform_scalar(value: float, method: str) -> float:
    if method == "raw":
        return float(value)
    if method == "ln":
        return float(np.log(value))
    if method == "log1p":
        return float(np.log1p(value))
    if method == "sqrt":
        return float(np.sqrt(value))
    raise ValueError(method)


def inverse_transform_scalar(value: float, method: str) -> float:
    if method == "raw":
        return float(value)
    if method == "ln":
        return float(np.exp(value))
    if method == "log1p":
        return float(np.expm1(value))
    if method == "sqrt":
        return float(value**2)
    raise ValueError(method)


def select_rows(values: pd.DataFrame, df: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "none":
        return pd.Series(True, index=values.index)
    if rule == "flag_false" and "extreme_outlier_any" in df.columns:
        return ~df["extreme_outlier_any"].astype(bool)
    median = values.median(axis=0)
    mad = (values - median).abs().median(axis=0).replace(0, np.nan)
    robust_z = 0.6745 * (values - median) / mad
    max_abs = robust_z.abs().max(axis=1).fillna(0)
    if rule.startswith("rz<="):
        threshold = float(rule.split("<=")[1])
        return max_abs <= threshold
    if rule.startswith("rz_count<="):
        threshold = int(rule.split("<=")[1])
        return robust_z.abs().gt(3.5).sum(axis=1) <= threshold
    if rule.startswith("quantile_"):
        q = float(rule.split("_")[1])
        upper = values.quantile(q)
        lower = values.quantile(1 - q)
        return ((values >= lower) & (values <= upper)).all(axis=1)
    raise ValueError(rule)


def apply_winsor(values: pd.DataFrame, q: float | None) -> pd.DataFrame:
    if q is None:
        return values.copy()
    lower = values.quantile(1 - q)
    upper = values.quantile(q)
    return values.clip(lower=lower, upper=upper, axis=1)


def compute_apcs(pca_values: pd.DataFrame, n_factors: int) -> dict[str, object]:
    arr = pca_values.to_numpy(dtype=float)
    means = arr.mean(axis=0)
    stds = arr.std(axis=0, ddof=1)
    z = (arr - means) / stds
    corr = np.corrcoef(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    raw_loadings = eigvecs[:, :n_factors] * np.sqrt(eigvals[:n_factors])
    loadings, rotation = varimax(raw_loadings)
    vectors = eigvecs[:, :n_factors] @ rotation
    fs = z @ vectors
    z0 = (np.zeros(len(METALS)) - means) / stds
    fs0 = z0 @ vectors
    apcs = fs - fs0
    # APCS signs are arbitrary. Orient each factor so most sample scores are positive
    # for easier physical interpretation; OLS products remain equivalent when refit.
    for i in range(apcs.shape[1]):
        if np.nanmedian(apcs[:, i]) < 0:
            apcs[:, i] *= -1
            fs[:, i] *= -1
            fs0[i] *= -1
            loadings[:, i] *= -1
            vectors[:, i] *= -1
    return {
        "apcs": apcs,
        "fs": fs,
        "fs0": fs0,
        "z0": z0,
        "loadings": loadings,
        "eigenvalues": eigvals,
        "corr": corr,
        "cumvar": float(np.sum(eigvals[:n_factors]) / len(eigvals)),
        "kmo": kmo_test(corr),
        "bartlett_p": bartlett_p(corr, len(pca_values)),
    }


def ols_fit(x: np.ndarray, y: np.ndarray) -> dict[str, object]:
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.pinv(design.T @ design) @ design.T @ y
    pred = design @ beta
    return finish_fit(design, x, y, beta, pred)


def fixed_intercept_ols_fit(x: np.ndarray, y: np.ndarray, intercept: float) -> dict[str, object]:
    beta_no_intercept = np.linalg.pinv(x.T @ x) @ x.T @ (y - intercept)
    beta = np.concatenate([[intercept], beta_no_intercept])
    design = np.column_stack([np.ones(len(x)), x])
    pred = intercept + x @ beta_no_intercept
    return finish_fit(design, x, y, beta, pred)


def stepwise_ols_fit(x: np.ndarray, y: np.ndarray, intercept: float | None) -> dict[str, object]:
    selected = list(range(x.shape[1]))
    best: dict[str, object] | None = None
    while selected:
        xs = x[:, selected]
        if intercept is None:
            fit = ols_fit(xs, y)
            predictor_p = np.asarray(fit["p_values"], dtype=float)[1:]
        else:
            fit = fixed_intercept_ols_fit(xs, y, intercept)
            predictor_p = np.asarray(fit["p_values"], dtype=float)[1:]
        fit["selected_indices"] = selected.copy()
        best = fit
        if len(predictor_p) == 0 or bool(np.all(predictor_p < 0.05)):
            break
        drop_pos = int(np.nanargmax(predictor_p))
        selected.pop(drop_pos)
    if best is None:
        if intercept is None:
            best = ols_fit(x[:, :1], y)
            best["selected_indices"] = [0]
        else:
            best = fixed_intercept_ols_fit(x[:, :1], y, intercept)
            best["selected_indices"] = [0]
    return best


def positive_stepwise_ols_fit(x: np.ndarray, y: np.ndarray, intercept: float | None) -> dict[str, object]:
    x_positive = np.clip(x, 0, None)
    selected = list(range(x_positive.shape[1]))
    best: dict[str, object] | None = None
    while selected:
        xs = x_positive[:, selected]
        if intercept is None:
            fit = ols_fit(xs, y)
        else:
            fit = fixed_intercept_ols_fit(xs, y, intercept)
        predictor_p = np.asarray(fit["p_values"], dtype=float)[1:]
        predictor_beta = np.asarray(fit["beta"], dtype=float)[1:]
        fit["selected_indices"] = selected.copy()
        best = fit
        if len(predictor_p) and bool(np.all(predictor_p < 0.05)) and bool(np.all(predictor_beta >= 0)):
            break
        bad_beta = np.where(predictor_beta < 0)[0]
        if len(bad_beta):
            drop_pos = int(bad_beta[np.argmin(predictor_beta[bad_beta])])
        else:
            drop_pos = int(np.nanargmax(predictor_p))
        selected.pop(drop_pos)
    if best is None:
        if intercept is None:
            best = ols_fit(x_positive[:, :1], y)
        else:
            best = fixed_intercept_ols_fit(x_positive[:, :1], y, intercept)
        best["selected_indices"] = [0]
    return best


def nnls_fit(x: np.ndarray, y: np.ndarray, intercept: float | None) -> dict[str, object]:
    if intercept is None:
        design = np.column_stack([np.ones(len(x)), np.clip(x, 0, None)])
        beta, _ = nnls(design, y)
        pred = design @ beta
        x_used = design[:, 1:]
        full_beta = beta
        design_for_stats = design
    else:
        x_used = np.clip(x, 0, None)
        beta_factors, _ = nnls(x_used, y - intercept)
        pred = intercept + x_used @ beta_factors
        full_beta = np.concatenate([[intercept], beta_factors])
        design_for_stats = np.column_stack([np.ones(len(x_used)), x_used])
    return finish_fit(design_for_stats, x_used, y, full_beta, pred)


def finish_fit(design: np.ndarray, x_for_contrib: np.ndarray, y: np.ndarray, beta: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    resid = y - pred
    n, params = design.shape
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - sse / sst) if sst > 0 else np.nan
    df_resid = max(n - params, 1)
    mse = sse / df_resid
    cov_beta = mse * np.linalg.pinv(design.T @ design)
    se = np.sqrt(np.clip(np.diag(cov_beta), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = beta / se
    p_values = 2 * stats.t.sf(np.abs(t_values), df_resid)
    ssr = max(sst - sse, 0)
    f_stat = float((ssr / (params - 1)) / mse) if mse > 0 and params > 1 else np.inf
    f_p = float(stats.f.sf(f_stat, params - 1, df_resid)) if np.isfinite(f_stat) else 0.0
    standardized = resid / (np.std(resid, ddof=1) if np.std(resid, ddof=1) > 0 else 1.0)
    shapiro_p = float(stats.shapiro(resid).pvalue) if 3 <= len(resid) <= 5000 else np.nan
    spearman = stats.spearmanr(pred, resid)
    return {
        "beta": beta,
        "pred": pred,
        "resid": resid,
        "standardized_resid": standardized,
        "r2": r2,
        "f_p": f_p,
        "p_values": p_values,
        "p_over_m": float(np.mean(pred) / np.mean(y)),
        "shapiro_p": shapiro_p,
        "resid_pred_spearman_p": float(spearman.pvalue),
        "extreme_resid_count": int(np.sum(np.abs(standardized) > 3)),
        "max_abs_std_resid": float(np.max(np.abs(standardized))),
        "contrib_x": x_for_contrib,
    }


def evaluate_scenario(df: pd.DataFrame, scenario: Scenario) -> dict[str, object]:
    raw = df[METALS].apply(pd.to_numeric, errors="coerce")
    raw = raw.apply(lambda s: s.fillna(s.mean()), axis=0)
    selected = select_rows(raw, df, scenario.outlier_rule)
    raw = raw.loc[selected].copy()
    raw_model = apply_winsor(raw, scenario.winsor)
    pca_values = transform_values(raw_model, scenario.pca_transform)
    target_values = transform_values(raw_model, scenario.regression_target)
    apcs_result = compute_apcs(pca_values, scenario.n_factors)
    x = np.asarray(apcs_result["apcs"], dtype=float)

    metrics = []
    neg_point_rates = []
    b0_ok = []
    all_t_ok = []
    resid_ok = []
    for metal in METALS:
        y = target_values[metal].to_numpy(dtype=float)
        bg = BACKGROUND[metal]
        if scenario.intercept_mode.startswith("local_"):
            mode = scenario.intercept_mode.replace("local_", "").replace("_fixed", "")
            local_source = raw_model[metal].astype(float)
            if mode == "min":
                bg = float(local_source.min())
            elif mode == "p01":
                bg = float(local_source.quantile(0.01))
            elif mode == "p05":
                bg = float(local_source.quantile(0.05))
            elif mode == "p10":
                bg = float(local_source.quantile(0.10))
            elif mode == "som1_p25" and "som_cluster" in df.columns:
                bg = float(raw_model.loc[df.loc[raw_model.index, "som_cluster"].eq(1), metal].quantile(0.25))
            elif mode == "som1_median" and "som_cluster" in df.columns:
                bg = float(raw_model.loc[df.loc[raw_model.index, "som_cluster"].eq(1), metal].median())
            else:
                raise ValueError(f"unsupported local background mode: {scenario.intercept_mode}")
        target_bg = transform_scalar(bg, scenario.regression_target)
        if scenario.regression == "ols" and scenario.intercept_mode == "free":
            fit = ols_fit(x, y)
        elif scenario.regression == "ols" and scenario.intercept_mode in {"background_fixed"} or (
            scenario.regression == "ols" and scenario.intercept_mode.startswith("local_")
        ):
            fit = fixed_intercept_ols_fit(x, y, target_bg)
        elif scenario.regression == "stepwise_ols" and scenario.intercept_mode == "free":
            fit = stepwise_ols_fit(x, y, None)
        elif scenario.regression == "stepwise_ols" and scenario.intercept_mode in {"background_fixed"} or (
            scenario.regression == "stepwise_ols" and scenario.intercept_mode.startswith("local_")
        ):
            fit = stepwise_ols_fit(x, y, target_bg)
        elif scenario.regression == "positive_stepwise_ols" and scenario.intercept_mode == "free":
            fit = positive_stepwise_ols_fit(x, y, None)
        elif scenario.regression == "positive_stepwise_ols" and scenario.intercept_mode in {"background_fixed"} or (
            scenario.regression == "positive_stepwise_ols" and scenario.intercept_mode.startswith("local_")
        ):
            fit = positive_stepwise_ols_fit(x, y, target_bg)
        elif scenario.regression == "nnls" and scenario.intercept_mode == "free":
            fit = nnls_fit(x, y, None)
        elif scenario.regression == "nnls" and scenario.intercept_mode in {"background_fixed"} or (
            scenario.regression == "nnls" and scenario.intercept_mode.startswith("local_")
        ):
            fit = nnls_fit(x, y, target_bg)
        else:
            raise ValueError(scenario)

        beta = np.asarray(fit["beta"], dtype=float)
        factor_beta = beta[1:]
        contrib = np.asarray(fit["contrib_x"], dtype=float) * factor_beta
        neg_point = float((contrib < 0).any(axis=1).mean() * 100)
        neg_cell = float((contrib < 0).mean() * 100)
        intercept = float(beta[0])
        intercept_original = inverse_transform_scalar(intercept, scenario.regression_target)
        b0_ratio = intercept_original / bg if bg else np.nan
        b0_match = bool(intercept_original > 0 and 0.5 <= b0_ratio <= 1.5)
        if scenario.intercept_mode == "background_fixed" or scenario.intercept_mode.startswith("local_"):
            b0_match = True
        p_values = np.asarray(fit["p_values"], dtype=float)
        predictor_p = p_values[1:]
        metrics.append(
            {
                "metal": metal,
                "r2": fit["r2"],
                "f_p": fit["f_p"],
                "p_over_m": fit["p_over_m"],
                "shapiro_p": fit["shapiro_p"],
                "resid_pred_spearman_p": fit["resid_pred_spearman_p"],
                "extreme_resid_count": fit["extreme_resid_count"],
                "max_abs_std_resid": fit["max_abs_std_resid"],
                "all_t_p_lt_0_05": bool(np.all(predictor_p < 0.05)),
                "any_t_p_lt_0_05": bool(np.any(predictor_p < 0.05)),
                "negative_point_pct": neg_point,
                "negative_cell_pct": neg_cell,
                "intercept": intercept,
                "intercept_original_mgkg": intercept_original,
                "target_background": target_bg,
                "b0_ratio": b0_ratio,
                "b0_match": b0_match,
                "selected_predictor_count": int(len(factor_beta)),
            }
        )
        neg_point_rates.append(neg_point)
        b0_ok.append(b0_match)
        all_t_ok.append(bool(np.all(predictor_p < 0.05)))
        resid_ok.append(bool(fit["shapiro_p"] >= 0.05 and fit["resid_pred_spearman_p"] >= 0.05 and fit["extreme_resid_count"] == 0))

    metrics_df = pd.DataFrame(metrics)
    loadings = pd.DataFrame(np.asarray(apcs_result["loadings"]), columns=[f"F{i}" for i in range(1, scenario.n_factors + 1)])
    loadings.insert(0, "metal", METALS)
    clear_factors = 0
    weak_factors = 0
    for factor in [f"F{i}" for i in range(1, scenario.n_factors + 1)]:
        count_high = int((loadings[factor].abs() > 0.7).sum())
        if count_high >= 1:
            clear_factors += 1
        if count_high == 0:
            weak_factors += 1
    min_r2_required = metrics_df.apply(lambda r: 0.65 if r["metal"] in {"Hg", "Cd"} else 0.70, axis=1)
    pass_flags = {
        "kmo": apcs_result["kmo"] >= 0.6,
        "bartlett": apcs_result["bartlett_p"] < 0.05,
        "n": len(raw_model) >= len(METALS) + 50,
        "cumvar": apcs_result["cumvar"] >= 0.70,
        "r2": bool((metrics_df["r2"].to_numpy() >= min_r2_required.to_numpy()).all()),
        "hard_r2": bool((metrics_df["r2"] >= 0.65).all()),
        "f": bool((metrics_df["f_p"] < 0.05).all()),
        "t_all": bool(metrics_df["all_t_p_lt_0_05"].all()),
        "pm": bool(metrics_df["p_over_m"].between(0.8, 1.2).all()),
        "residual": bool(all(resid_ok)),
        "negative": float(np.mean(neg_point_rates)) < 10,
        "b0": bool(all(b0_ok)),
        "loading": weak_factors == 0,
    }
    score = sum(int(v) for v in pass_flags.values())
    return {
        "scenario": scenario,
        "metrics": metrics_df,
        "loadings": loadings,
        "n": len(raw_model),
        "kmo": apcs_result["kmo"],
        "bartlett_p": apcs_result["bartlett_p"],
        "cumvar": apcs_result["cumvar"],
        "min_r2": float(metrics_df["r2"].min()),
        "mean_r2": float(metrics_df["r2"].mean()),
        "neg_point_mean": float(np.mean(neg_point_rates)),
        "all_t_count": int(metrics_df["all_t_p_lt_0_05"].sum()),
        "resid_ok_count": int(sum(resid_ok)),
        "b0_ok_count": int(sum(b0_ok)),
        "clear_factors": clear_factors,
        "pass_flags": pass_flags,
        "score": score,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = read_csv(INPUT)
    scenarios = []
    pca_transforms = ["raw", "ln", "log1p", "sqrt"]
    regression_targets = ["raw", "ln", "log1p", "sqrt"]
    outlier_rules = ["none", "flag_false", "rz_count<=0", "rz_count<=1", "rz_count<=2", "rz<=3.5", "rz<=4.5", "rz<=6.0"]
    winsors = [None, 0.99, 0.975, 0.95]
    regressions = ["ols", "nnls", "stepwise_ols", "positive_stepwise_ols"]
    intercept_modes = ["free", "background_fixed"]
    idx = 0
    for pca_t in pca_transforms:
        for target_t in regression_targets:
            for out_rule in outlier_rules:
                for winsor in winsors:
                    for n_factors in range(3, 7):
                        for reg in regressions:
                            for intercept in intercept_modes:
                                idx += 1
                                scenarios.append(
                                    Scenario(
                                        name=f"S{idx:05d}",
                                        pca_transform=pca_t,
                                        regression_target=target_t,
                                        outlier_rule=out_rule,
                                        winsor=winsor,
                                        n_factors=n_factors,
                                        regression=reg,
                                        intercept_mode=intercept,
                                    )
                                )
    rows = []
    best: dict[str, object] | None = None
    best_key = (-1, -np.inf, -np.inf, -np.inf)
    for scenario in scenarios:
        try:
            result = evaluate_scenario(df, scenario)
        except Exception as exc:
            rows.append({"name": scenario.name, "error": str(exc)})
            continue
        flags = result["pass_flags"]
        row = {
            "name": scenario.name,
            "pca_transform": scenario.pca_transform,
            "regression_target": scenario.regression_target,
            "outlier_rule": scenario.outlier_rule,
            "winsor": scenario.winsor,
            "n_factors": scenario.n_factors,
            "regression": scenario.regression,
            "intercept_mode": scenario.intercept_mode,
            "n": result["n"],
            "kmo": result["kmo"],
            "bartlett_p": result["bartlett_p"],
            "cumvar": result["cumvar"],
            "min_r2": result["min_r2"],
            "mean_r2": result["mean_r2"],
            "neg_point_mean": result["neg_point_mean"],
            "all_t_count": result["all_t_count"],
            "resid_ok_count": result["resid_ok_count"],
            "b0_ok_count": result["b0_ok_count"],
            "clear_factors": result["clear_factors"],
            "score": result["score"],
            **{f"pass_{k}": v for k, v in flags.items()},
        }
        rows.append(row)
        key = (
            int(result["score"]),
            float(result["min_r2"]),
            -float(result["neg_point_mean"]),
            float(result["cumvar"]),
        )
        if key > best_key:
            best_key = key
            best = result

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "optimization_scenarios_summary.csv", index=False, encoding="utf-8-sig")
    if best is not None:
        scenario = best["scenario"]
        best["metrics"].to_csv(OUT_DIR / "best_scenario_metrics.csv", index=False, encoding="utf-8-sig")
        best["loadings"].to_csv(OUT_DIR / "best_scenario_loadings.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([{
            "name": scenario.name,
            "pca_transform": scenario.pca_transform,
            "regression_target": scenario.regression_target,
            "outlier_rule": scenario.outlier_rule,
            "winsor": scenario.winsor,
            "n_factors": scenario.n_factors,
            "regression": scenario.regression,
            "intercept_mode": scenario.intercept_mode,
            "n": best["n"],
            "kmo": best["kmo"],
            "bartlett_p": best["bartlett_p"],
            "cumvar": best["cumvar"],
            "min_r2": best["min_r2"],
            "mean_r2": best["mean_r2"],
            "neg_point_mean": best["neg_point_mean"],
            "score": best["score"],
            **{f"pass_{k}": v for k, v in best["pass_flags"].items()},
        }]).to_csv(OUT_DIR / "best_scenario_summary.csv", index=False, encoding="utf-8-sig")
        print("Best scenario:", scenario)
        print("Score:", best["score"])
        print("Pass flags:", best["pass_flags"])
        print("n/kmo/cumvar/min_r2/neg:", best["n"], best["kmo"], best["cumvar"], best["min_r2"], best["neg_point_mean"])
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
