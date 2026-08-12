# -*- coding: utf-8 -*-
"""
Reproducible SOM analysis for heavy-metal soil/sediment data.

This script is intentionally self-contained. It avoids scipy/sklearn/matplotlib
so it can run in the bundled Codex Python runtime that provides numpy, pandas,
Pillow, and reportlab only.
"""

from __future__ import annotations

import csv
import html
import math
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
INPUT_CSV = PROJECT_DIR / "输入文件" / "原始数据表层.csv"
OUTPUT_DIR = PROJECT_DIR / "输出数据"
FIG_DIR = OUTPUT_DIR / "figures"
PRIMARY_FIG_DIR = FIG_DIR / "primary"
SUPP_FIG_DIR = FIG_DIR / "supplementary"

POLLUTANT_COLS = ["As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"]
AUXILIARY_COLS = [
    "PH",
    "Depth_Category",
    "Longitude",
    "Latitude",
    "DIST_Dump",
    "DIST_Plant",
    "DIST_Rood",
    "Elevation_30m",
    "Fe_Index_10m",
    "NDVI_10m",
    "RASTERVALU",
    "Slope_30m",
]
COLUMN_ALIASES = {
    "D_Mine": "DIST_Dump",
    "D_Plant": "DIST_Plant",
    "D_Road": "DIST_Rood",
    "Elevation": "Elevation_30m",
    "Fe_Index": "Fe_Index_10m",
    "NDVI": "NDVI_10m",
    "Slope": "Slope_30m",
}
SEEDS = [20240610, 20240611, 20240612, 20240613, 20240614, 20240615, 20240616, 20240617]
GRID_CANDIDATES = [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (8, 9)]
MAX_K = 8
FINAL_K_OVERRIDE: int | None = 3
FINAL_CLUSTERING_METHOD = "robust_pca_consistent"
PCA_CLUSTER_CLIP_Z = 1.5
PCA_CLUSTER_N_PCS = 3


OKABE_ITO = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#F0E442",
    "#000000",
]

VIRIDIS_STOPS = [
    (0.00, "#440154"),
    (0.25, "#3B528B"),
    (0.50, "#21918C"),
    (0.75, "#5EC962"),
    (1.00, "#FDE725"),
]

CIVIDIS_STOPS = [
    (0.00, "#00204C"),
    (0.25, "#31446B"),
    (0.50, "#666870"),
    (0.75, "#A58D57"),
    (1.00, "#FFE945"),
]

DIVERGING_STOPS = [
    (0.00, "#2166AC"),
    (0.25, "#67A9CF"),
    (0.50, "#F7F7F7"),
    (0.75, "#EF8A62"),
    (1.00, "#B2182B"),
]


def ensure_dirs() -> None:
    for d in [OUTPUT_DIR, FIG_DIR, PRIMARY_FIG_DIR, SUPP_FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def normalize_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for source, target in COLUMN_ALIASES.items():
        if target not in out.columns and source in out.columns:
            out[target] = out[source]
    return out


def hex_to_rgb(color: str) -> Tuple[int, int, int]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_hex(rgb: Sequence[int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(max(0, min(255, x))) for x in rgb))


def interpolate_color(stops: Sequence[Tuple[float, str]], t: float) -> str:
    t = float(max(0.0, min(1.0, t)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            r0, g0, b0 = hex_to_rgb(c0)
            r1, g1, b1 = hex_to_rgb(c1)
            return rgb_to_hex(
                (
                    r0 + f * (r1 - r0),
                    g0 + f * (g1 - g0),
                    b0 + f * (b1 - b0),
                )
            )
    return stops[-1][1]


def value_to_color(
    value: float,
    vmin: float,
    vmax: float,
    stops: Sequence[Tuple[float, str]] = VIRIDIS_STOPS,
) -> str:
    if not np.isfinite(value):
        return "#D9D9D9"
    if vmax <= vmin:
        return interpolate_color(stops, 0.5)
    return interpolate_color(stops, (value - vmin) / (vmax - vmin))


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_two_sided_p(z: float) -> float:
    return 2.0 * (1.0 - normal_cdf(abs(z)))


def fdr_bh(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    out = np.full(n, np.nan)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / (np.arange(len(ranked)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    q_original = np.empty_like(q)
    q_original[order] = q
    out[np.where(valid)[0]] = q_original
    return out


def rankdata(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def skewness(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 3:
        return np.nan
    m = a.mean()
    s = a.std(ddof=1)
    if s == 0:
        return 0.0
    return float(np.mean(((a - m) / s) ** 3))


def kurtosis_excess(x: Sequence[float]) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 4:
        return np.nan
    m = a.mean()
    s = a.std(ddof=1)
    if s == 0:
        return 0.0
    return float(np.mean(((a - m) / s) ** 4) - 3.0)


def robust_z_scores(frame: pd.DataFrame) -> pd.DataFrame:
    med = frame.median(axis=0)
    mad = (frame - med).abs().median(axis=0)
    mad = mad.replace(0, np.nan)
    rz = 0.6745 * (frame - med) / mad
    return rz.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def kruskal_h(values: Sequence[float], groups: Sequence[int]) -> float:
    x = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    mask = np.isfinite(x)
    x = x[mask]
    g = g[mask]
    n = len(x)
    if n < 3 or len(np.unique(g)) < 2:
        return np.nan
    r = rankdata(x)
    h = 0.0
    for group in np.unique(g):
        rg = r[g == group]
        if len(rg) > 0:
            h += len(rg) * (rg.mean() - (n + 1) / 2.0) ** 2
    h *= 12.0 / (n * (n + 1))
    _, counts = np.unique(x, return_counts=True)
    tie_correction = 1.0 - np.sum(counts**3 - counts) / (n**3 - n)
    if tie_correction > 0:
        h /= tie_correction
    return float(h)


def permutation_kw_p(
    values: Sequence[float], groups: Sequence[int], observed_h: float, seed: int = 20240610, n_perm: int = 999
) -> float:
    rng = np.random.default_rng(seed)
    g = np.asarray(groups).copy()
    if not np.isfinite(observed_h):
        return np.nan
    count = 0
    for _ in range(n_perm):
        rng.shuffle(g)
        if kruskal_h(values, g) >= observed_h - 1e-12:
            count += 1
    return (count + 1.0) / (n_perm + 1.0)


def mann_whitney_p(values_a: Sequence[float], values_b: Sequence[float]) -> Tuple[float, float]:
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan
    combined = np.concatenate([a, b])
    ranks = rankdata(combined)
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mean_u = n1 * n2 / 2.0
    _, counts = np.unique(combined, return_counts=True)
    tie_term = np.sum(counts**3 - counts)
    n = n1 + n2
    var_u = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var_u <= 0:
        return float(u1), np.nan
    z = (u1 - mean_u) / math.sqrt(var_u)
    return float(u1), float(normal_two_sided_p(z))


def adjusted_rand_index(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    if len(a) != len(b):
        raise ValueError("ARI requires equal length labels.")
    n = len(a)
    if n < 2:
        return 1.0

    def comb2(x: np.ndarray | float) -> np.ndarray | float:
        return x * (x - 1) / 2.0

    a_vals = np.unique(a)
    b_vals = np.unique(b)
    contingency = np.zeros((len(a_vals), len(b_vals)), dtype=float)
    for i, av in enumerate(a_vals):
        for j, bv in enumerate(b_vals):
            contingency[i, j] = np.sum((a == av) & (b == bv))
    sum_comb = comb2(contingency).sum()
    row_comb = comb2(contingency.sum(axis=1)).sum()
    col_comb = comb2(contingency.sum(axis=0)).sum()
    total_comb = comb2(n)
    expected = row_comb * col_comb / total_comb if total_comb else 0.0
    max_index = 0.5 * (row_comb + col_comb)
    denom = max_index - expected
    if denom == 0:
        return 1.0
    return float((sum_comb - expected) / denom)


def pairwise_distances(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = x if y is None else np.asarray(y, dtype=float)
    x2 = np.sum(x * x, axis=1)[:, None]
    y2 = np.sum(y * y, axis=1)[None, :]
    d2 = np.maximum(x2 + y2 - 2 * x @ y.T, 0.0)
    return np.sqrt(d2)


def hex_coordinates(rows: int, cols: int) -> np.ndarray:
    coords = []
    for r in range(rows):
        for c in range(cols):
            coords.append([c + 0.5 * (r % 2), r * math.sqrt(3) / 2.0])
    return np.asarray(coords, dtype=float)


def hex_adjacency_distance(coords: np.ndarray) -> np.ndarray:
    d = pairwise_distances(coords)
    return d


@dataclass
class HexSOM:
    rows: int
    cols: int
    n_features: int
    seed: int

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.coords = hex_coordinates(self.rows, self.cols)
        self.grid_dists = hex_adjacency_distance(self.coords)
        self.weights = np.zeros((self.rows * self.cols, self.n_features), dtype=float)

    @property
    def n_nodes(self) -> int:
        return self.rows * self.cols

    def fit(
        self,
        x: np.ndarray,
        iterations: int,
        alpha_start: float = 0.45,
        alpha_end: float = 0.03,
        sigma_start: float | None = None,
        sigma_end: float = 0.75,
    ) -> "HexSOM":
        n = x.shape[0]
        sigma_start = sigma_start or max(self.rows, self.cols) / 2.0
        idx = self.rng.choice(n, self.n_nodes, replace=self.n_nodes > n)
        self.weights = x[idx].copy()
        self.weights += self.rng.normal(0, 0.02, size=self.weights.shape)
        for t in range(iterations):
            frac = t / max(iterations - 1, 1)
            alpha = alpha_start * (alpha_end / alpha_start) ** frac
            sigma = sigma_start * (sigma_end / sigma_start) ** frac
            xi = x[self.rng.integers(0, n)]
            d2 = np.sum((self.weights - xi) ** 2, axis=1)
            bmu = int(np.argmin(d2))
            h = np.exp(-(self.grid_dists[bmu] ** 2) / (2.0 * sigma**2))
            self.weights += alpha * h[:, None] * (xi - self.weights)
        return self

    def bmu(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = pairwise_distances(x, self.weights)
        order = np.argsort(d, axis=1)
        best = order[:, 0]
        second = order[:, 1] if self.n_nodes > 1 else order[:, 0]
        best_dist = d[np.arange(x.shape[0]), best]
        return best, second, best_dist


def som_metrics(som: HexSOM, x: np.ndarray) -> Dict[str, float]:
    bmu, second, dist = som.bmu(x)
    qe = float(dist.mean())
    adjacent = som.grid_dists[bmu, second] <= 1.01
    te = float(1.0 - adjacent.mean())
    sse = float(np.sum(dist**2))
    tss = float(np.sum((x - x.mean(axis=0)) ** 2))
    explained = float(1.0 - sse / tss) if tss > 0 else np.nan
    hits = np.bincount(bmu, minlength=som.n_nodes)
    empty_ratio = float((hits == 0).mean())
    max_hit_share = float(hits.max() / len(x))
    entropy = 0.0
    p = hits[hits > 0] / len(x)
    if len(p) > 1:
        entropy = float(-(p * np.log(p)).sum() / np.log(som.n_nodes))
    return {
        "QE": qe,
        "TE": te,
        "explained_variance": explained,
        "empty_node_ratio": empty_ratio,
        "max_hit_share": max_hit_share,
        "hit_entropy": entropy,
        "SSE": sse,
    }


def u_matrix(weights: np.ndarray, coords: np.ndarray) -> np.ndarray:
    node_dists = pairwise_distances(coords)
    code_dists = pairwise_distances(weights)
    out = []
    for i in range(len(weights)):
        neighbors = (node_dists[i] > 0) & (node_dists[i] <= 1.01)
        out.append(code_dists[i, neighbors].mean() if neighbors.any() else 0.0)
    return np.asarray(out)


def kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centers = np.empty((k, x.shape[1]), dtype=float)
    centers[0] = x[rng.integers(0, n)]
    closest = np.sum((x - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        total = closest.sum()
        if total <= 0:
            centers[i] = x[rng.integers(0, n)]
        else:
            centers[i] = x[rng.choice(n, p=closest / total)]
        closest = np.minimum(closest, np.sum((x - centers[i]) ** 2, axis=1))
    return centers


def kmeans_fit(
    x: np.ndarray,
    k: int,
    seed: int,
    n_init: int = 30,
    max_iter: int = 200,
) -> Tuple[np.ndarray, np.ndarray, float]:
    best_labels = None
    best_centers = None
    best_inertia = np.inf
    rng = np.random.default_rng(seed)
    for _ in range(n_init):
        centers = kmeans_pp_init(x, k, rng)
        labels = np.zeros(x.shape[0], dtype=int)
        for _iter in range(max_iter):
            d2 = pairwise_distances(x, centers) ** 2
            new_labels = np.argmin(d2, axis=1)
            new_centers = centers.copy()
            for j in range(k):
                mask = new_labels == j
                if mask.any():
                    new_centers[j] = x[mask].mean(axis=0)
                else:
                    new_centers[j] = x[rng.integers(0, x.shape[0])]
            if np.array_equal(new_labels, labels) and _iter > 0:
                centers = new_centers
                labels = new_labels
                break
            centers = new_centers
            labels = new_labels
        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()
    return best_labels, best_centers, best_inertia


def silhouette_score(x: np.ndarray, labels: Sequence[int]) -> float:
    labels = np.asarray(labels)
    d = pairwise_distances(x)
    scores = []
    for i in range(len(x)):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            scores.append(0.0)
            continue
        a = d[i, same].mean()
        b_vals = []
        for lab in np.unique(labels):
            if lab == labels[i]:
                continue
            mask = labels == lab
            if mask.any():
                b_vals.append(d[i, mask].mean())
        b = min(b_vals) if b_vals else 0.0
        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def davies_bouldin_index(x: np.ndarray, labels: Sequence[int], centers: np.ndarray) -> float:
    labels = np.asarray(labels)
    unique = np.unique(labels)
    scatter = {}
    for lab in unique:
        mask = labels == lab
        scatter[lab] = float(np.mean(pairwise_distances(x[mask], centers[[lab]]))) if mask.any() else 0.0
    max_ratios = []
    for i in unique:
        vals = []
        for j in unique:
            if i == j:
                continue
            denom = float(np.linalg.norm(centers[i] - centers[j]))
            vals.append((scatter[i] + scatter[j]) / denom if denom > 0 else np.inf)
        max_ratios.append(max(vals))
    return float(np.mean(max_ratios))


def calinski_harabasz_index(x: np.ndarray, labels: Sequence[int], centers: np.ndarray) -> float:
    labels = np.asarray(labels)
    n = x.shape[0]
    k = len(np.unique(labels))
    if k <= 1 or n <= k:
        return np.nan
    grand = x.mean(axis=0)
    b = 0.0
    w = 0.0
    for lab in np.unique(labels):
        mask = labels == lab
        ni = mask.sum()
        b += ni * np.sum((centers[lab] - grand) ** 2)
        w += np.sum((x[mask] - centers[lab]) ** 2)
    if w <= 0:
        return np.inf
    return float((b / (k - 1)) / (w / (n - k)))


def gap_statistic(
    x: np.ndarray,
    k: int,
    observed_inertia: float,
    seed: int,
    b: int = 60,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    mins = x.min(axis=0)
    maxs = x.max(axis=0)
    logs = []
    for i in range(b):
        ref = rng.uniform(mins, maxs, size=x.shape)
        _, _, inertia = kmeans_fit(ref, k, seed + 10000 + i, n_init=8, max_iter=100)
        logs.append(math.log(max(inertia, 1e-12)))
    logs = np.asarray(logs)
    gap = logs.mean() - math.log(max(observed_inertia, 1e-12))
    sk = logs.std(ddof=1) * math.sqrt(1.0 + 1.0 / b)
    return float(gap), float(sk)


def metadata_lod_scan(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        counts = {field: 0 for field in fields}
        total = {field: 0 for field in fields}
        for row in reader:
            for field in fields:
                val = str(row.get(field, "")).strip()
                if val != "":
                    total[field] += 1
                if val.startswith("<") or val.upper() in {"ND", "N.D.", "BDL", "NA"}:
                    counts[field] += 1
        for field in fields:
            rows.append(
                {
                    "column": field,
                    "non_empty_n": total[field],
                    "explicit_below_lod_or_nd_count": counts[field],
                    "explicit_below_lod_or_nd_percent": 100.0 * counts[field] / total[field]
                    if total[field]
                    else 0.0,
                }
            )
    return pd.DataFrame(rows)


def compute_qc(df: pd.DataFrame, lod_scan: pd.DataFrame) -> pd.DataFrame:
    rows = []
    numeric_cols = []
    for col in df.columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.notna().sum() > 0 and converted.notna().sum() >= df[col].notna().sum() * 0.95:
            numeric_cols.append(col)
    for col in df.columns:
        is_num = col in numeric_cols
        s = pd.to_numeric(df[col], errors="coerce") if is_num else df[col]
        row = {
            "variable": col,
            "role": "primary_SOM_input" if col in POLLUTANT_COLS else ("auxiliary_metadata" if col in AUXILIARY_COLS else "identifier_or_other"),
            "include_primary_SOM": col in POLLUTANT_COLS,
            "n": int(df[col].notna().sum()),
            "missing_n": int(df[col].isna().sum()),
            "missing_percent": float(df[col].isna().mean() * 100),
            "non_numeric_or_text": not is_num,
            "below_lod_or_nd_count": int(
                lod_scan.loc[lod_scan["column"] == col, "explicit_below_lod_or_nd_count"].iloc[0]
            )
            if col in lod_scan["column"].values
            else 0,
            "mean": np.nan,
            "sd": np.nan,
            "median": np.nan,
            "min": np.nan,
            "max": np.nan,
            "cv": np.nan,
            "skewness": np.nan,
            "kurtosis_excess": np.nan,
            "iqr_outlier_n": np.nan,
            "extreme_outlier_n_3iqr": np.nan,
            "log10x1_recommended": False,
            "boxcox_considered": False,
            "som_suitability_note": "",
        }
        if is_num:
            arr = s.to_numpy(dtype=float)
            finite = arr[np.isfinite(arr)]
            if len(finite) > 0:
                q1, q3 = np.percentile(finite, [25, 75])
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                lower_extreme = q1 - 3.0 * iqr
                upper_extreme = q3 + 3.0 * iqr
                mean = finite.mean()
                sd = finite.std(ddof=1) if len(finite) > 1 else 0.0
                cv = sd / mean if mean != 0 else np.nan
                sk = skewness(finite)
                ku = kurtosis_excess(finite)
                row.update(
                    {
                        "mean": float(mean),
                        "sd": float(sd),
                        "median": float(np.median(finite)),
                        "min": float(finite.min()),
                        "max": float(finite.max()),
                        "cv": float(cv),
                        "skewness": float(sk),
                        "kurtosis_excess": float(ku),
                        "iqr_outlier_n": int(((finite < lower) | (finite > upper)).sum()),
                        "extreme_outlier_n_3iqr": int(((finite < lower_extreme) | (finite > upper_extreme)).sum()),
                        "log10x1_recommended": bool(col in POLLUTANT_COLS and (abs(sk) > 1.0 or (np.isfinite(cv) and cv > 0.8))),
                        "boxcox_considered": bool(col in POLLUTANT_COLS and finite.min() > 0 and abs(sk) > 1.0),
                    }
                )
        if col in POLLUTANT_COLS:
            row["som_suitability_note"] = (
                "Included. Concentration variable; transformed by log10(x+1) if skewed, then z-score standardized."
            )
        elif col in AUXILIARY_COLS:
            row["som_suitability_note"] = (
                "Retained for interpretation/cross-validation, not used as primary SOM input."
            )
        else:
            row["som_suitability_note"] = "Identifier or non-target column; not used as SOM input."
        rows.append(row)
    return pd.DataFrame(rows)


def standardize_pollutants(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    numeric = df[POLLUTANT_COLS].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        numeric = numeric.apply(lambda s: s.fillna(s.median()), axis=0)
    logged = np.log10(numeric + 1.0)
    mean = logged.mean(axis=0)
    sd = logged.std(axis=0, ddof=1).replace(0, 1.0)
    z = (logged - mean) / sd
    rz = robust_z_scores(logged)
    out = df.copy()
    for col in POLLUTANT_COLS:
        out[f"log10x1_{col}"] = logged[col]
        out[f"z_{col}"] = z[col]
        out[f"robust_z_{col}"] = rz[col]
        out[f"extreme_outlier_{col}"] = rz[col].abs() > 3.5
    out["som_pollution_zmean"] = z.mean(axis=1)
    out["extreme_outlier_any"] = out[[f"extreme_outlier_{c}" for c in POLLUTANT_COLS]].any(axis=1)
    out["extreme_outlier_count"] = out[[f"extreme_outlier_{c}" for c in POLLUTANT_COLS]].sum(axis=1)
    params = pd.DataFrame(
        {
            "variable": POLLUTANT_COLS,
            "log10x1_mean": [mean[c] for c in POLLUTANT_COLS],
            "log10x1_sd": [sd[c] for c in POLLUTANT_COLS],
        }
    )
    return out, logged, z, params


def run_grid_search(x: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, list]]:
    quality_records = []
    model_store: Dict[str, list] = {}
    n = x.shape[0]
    for rows, cols in GRID_CANDIDATES:
        grid_key = f"{rows}x{cols}"
        model_store[grid_key] = []
        n_nodes = rows * cols
        iterations = int(max(6000, min(30000, n * n_nodes * 8)))
        for seed in SEEDS:
            som = HexSOM(rows, cols, x.shape[1], seed).fit(x, iterations=iterations)
            metrics = som_metrics(som, x)
            bmu, _, dist = som.bmu(x)
            rec = {
                "grid": grid_key,
                "rows": rows,
                "cols": cols,
                "n_nodes": n_nodes,
                "seed": seed,
                "iterations": iterations,
                **metrics,
            }
            quality_records.append(rec)
            model_store[grid_key].append(
                {
                    "som": som,
                    "metrics": metrics,
                    "bmu": bmu,
                    "dist": dist,
                    "seed": seed,
                    "iterations": iterations,
                }
            )
    quality = pd.DataFrame(quality_records)
    stability_rows = []
    for grid_key, models in model_store.items():
        n_nodes = models[0]["som"].n_nodes
        max_stability_k = min(6, n_nodes - 1)
        ari_values = []
        for k in range(2, max_stability_k + 1):
            sample_clusterings = []
            for model in models:
                labels, _, _ = kmeans_fit(model["som"].weights, k, seed=91000 + k, n_init=20)
                sample_clusterings.append(labels[model["bmu"]])
            for a, b in combinations(range(len(sample_clusterings)), 2):
                ari_values.append(adjusted_rand_index(sample_clusterings[a], sample_clusterings[b]))
        stability_rows.append(
            {
                "grid": grid_key,
                "seed_ARI_mean": float(np.mean(ari_values)) if ari_values else np.nan,
                "seed_ARI_sd": float(np.std(ari_values, ddof=1)) if len(ari_values) > 1 else np.nan,
                "seed_ARI_min": float(np.min(ari_values)) if ari_values else np.nan,
                "stability_k_range": f"2-{max_stability_k}",
            }
        )
    stability = pd.DataFrame(stability_rows)
    summary = (
        quality.groupby(["grid", "rows", "cols", "n_nodes", "iterations"], as_index=False)
        .agg(
            QE_mean=("QE", "mean"),
            QE_sd=("QE", "std"),
            TE_mean=("TE", "mean"),
            TE_sd=("TE", "std"),
            explained_variance_mean=("explained_variance", "mean"),
            explained_variance_sd=("explained_variance", "std"),
            empty_node_ratio_mean=("empty_node_ratio", "mean"),
            empty_node_ratio_sd=("empty_node_ratio", "std"),
            max_hit_share_mean=("max_hit_share", "mean"),
            max_hit_share_sd=("max_hit_share", "std"),
            hit_entropy_mean=("hit_entropy", "mean"),
        )
        .merge(stability, on="grid", how="left")
    )
    empirical_nodes = 5.0 * math.sqrt(n)
    summary["empirical_nodes_5sqrtN"] = empirical_nodes
    summary["mean_samples_per_node"] = n / summary["n_nodes"]
    for col, ascending in [
        ("QE_mean", True),
        ("TE_mean", True),
        ("empty_node_ratio_mean", True),
        ("max_hit_share_mean", True),
        ("explained_variance_mean", False),
        ("seed_ARI_mean", False),
    ]:
        summary[f"rank_{col}"] = summary[col].rank(method="average", ascending=ascending)
    summary["selection_score"] = (
        0.25 * summary["rank_QE_mean"]
        + 0.25 * summary["rank_TE_mean"]
        + 0.15 * summary["rank_empty_node_ratio_mean"]
        + 0.15 * summary["rank_max_hit_share_mean"]
        + 0.10 * summary["rank_explained_variance_mean"]
        + 0.10 * summary["rank_seed_ARI_mean"]
    )
    feasible = summary[
        (summary["empty_node_ratio_mean"] <= 0.45)
        & (summary["max_hit_share_mean"] <= 0.25)
        & (summary["mean_samples_per_node"] >= 2.5)
    ].copy()
    if feasible.empty:
        feasible = summary.copy()
    chosen_grid = feasible.sort_values(["selection_score", "TE_mean", "QE_mean"]).iloc[0]["grid"]
    summary["selected_final_grid"] = summary["grid"] == chosen_grid
    return quality, summary, model_store


def choose_representative_model(summary: pd.DataFrame, model_store: Dict[str, list]) -> Dict:
    grid = str(summary.loc[summary["selected_final_grid"], "grid"].iloc[0])
    models = model_store[grid]
    qes = np.array([m["metrics"]["QE"] for m in models])
    tes = np.array([m["metrics"]["TE"] for m in models])
    empties = np.array([m["metrics"]["empty_node_ratio"] for m in models])
    score = (
        ((qes - np.median(qes)) / (np.std(qes) + 1e-9)) ** 2
        + ((tes - np.median(tes)) / (np.std(tes) + 1e-9)) ** 2
        + ((empties - np.median(empties)) / (np.std(empties) + 1e-9)) ** 2
    )
    return models[int(np.argmin(score))]


def validate_clusters(weights: np.ndarray, sample_bmu: np.ndarray, seed: int) -> Tuple[pd.DataFrame, Dict[int, dict]]:
    rows = []
    models = {}
    max_k = min(MAX_K, weights.shape[0] - 1)
    for k in range(2, max_k + 1):
        labels, centers, inertia = kmeans_fit(weights, k, seed=seed + 700 + k, n_init=100)
        sample_labels = labels[sample_bmu]
        sil = silhouette_score(weights, labels)
        dbi = davies_bouldin_index(weights, labels, centers)
        ch = calinski_harabasz_index(weights, labels, centers)
        gap, sk = gap_statistic(weights, k, inertia, seed=seed + 900 + k, b=60)
        counts = pd.Series(sample_labels).value_counts()
        node_counts = pd.Series(labels).value_counts()
        rows.append(
            {
                "k": k,
                "silhouette": sil,
                "davies_bouldin": dbi,
                "calinski_harabasz": ch,
                "gap": gap,
                "gap_se": sk,
                "codebook_inertia": inertia,
                "min_sample_cluster_n": int(counts.min()),
                "min_sample_cluster_share": float(counts.min() / len(sample_labels)),
                "max_sample_cluster_share": float(counts.max() / len(sample_labels)),
                "min_node_cluster_n": int(node_counts.min()),
            }
        )
        models[k] = {"labels": labels, "centers": centers, "inertia": inertia, "sample_labels": sample_labels}
    val = pd.DataFrame(rows)
    for col, ascending in [
        ("silhouette", False),
        ("davies_bouldin", True),
        ("calinski_harabasz", False),
        ("gap", False),
        ("min_sample_cluster_share", False),
    ]:
        val[f"rank_{col}"] = val[col].rank(method="average", ascending=ascending)
    val["small_cluster_penalty"] = np.where(val["min_sample_cluster_share"] < 0.05, 2.0, 0.0)
    val["cluster_selection_score"] = (
        0.25 * val["rank_silhouette"]
        + 0.20 * val["rank_davies_bouldin"]
        + 0.20 * val["rank_calinski_harabasz"]
        + 0.20 * val["rank_gap"]
        + 0.15 * val["rank_min_sample_cluster_share"]
        + val["small_cluster_penalty"]
    )
    gap_recommend = None
    for i in range(len(val) - 1):
        if val.loc[i, "gap"] >= val.loc[i + 1, "gap"] - val.loc[i + 1, "gap_se"]:
            gap_recommend = int(val.loc[i, "k"])
            break
    val["gap_one_se_recommended"] = val["k"] == gap_recommend
    best_k_auto = int(val.sort_values(["cluster_selection_score", "davies_bouldin"]).iloc[0]["k"])
    best_k = best_k_auto
    if FINAL_K_OVERRIDE is not None and FINAL_K_OVERRIDE in set(val["k"].astype(int)):
        best_k = FINAL_K_OVERRIDE
    val["auto_selected_k"] = val["k"] == best_k_auto
    val["selected_k"] = val["k"] == best_k
    return val, models


def remap_clusters_by_intensity(sample_labels: np.ndarray, node_labels: np.ndarray, x_z: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    intensity = pd.DataFrame({"cluster": sample_labels, "zmean": x_z.mean(axis=1).to_numpy()})
    order = intensity.groupby("cluster")["zmean"].mean().sort_values().index.tolist()
    mapping = {old: new_i + 1 for new_i, old in enumerate(order)}
    sample_new = np.array([mapping[x] for x in sample_labels], dtype=int)
    node_new = np.array([mapping[x] for x in node_labels], dtype=int)
    return sample_new, node_new, mapping


def pca_svd(x: np.ndarray, columns: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x0 = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(x0, full_matrices=False)
    eig = s**2 / (x.shape[0] - 1)
    explained = eig / eig.sum()
    scores = u * s
    loadings = vt.T
    loading_df = pd.DataFrame(loadings, index=columns, columns=[f"PC{i+1}" for i in range(loadings.shape[1])])
    loading_df.insert(0, "variable", loading_df.index)
    score_df = pd.DataFrame(scores, columns=[f"PC{i+1}" for i in range(scores.shape[1])])
    exp_df = pd.DataFrame(
        {
            "PC": [f"PC{i+1}" for i in range(len(explained))],
            "eigenvalue": eig,
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": np.cumsum(explained),
        }
    )
    return loading_df.reset_index(drop=True), score_df, exp_df


def robust_pca_consistent_clusters(
    x_z: pd.DataFrame,
    final_k: int,
    seed: int = 20240629,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    clipped = x_z[POLLUTANT_COLS].clip(-PCA_CLUSTER_CLIP_Z, PCA_CLUSTER_CLIP_Z)
    loadings, scores, explained = pca_svd(clipped.to_numpy(dtype=float), POLLUTANT_COLS)
    n_pcs = min(PCA_CLUSTER_N_PCS, scores.shape[1])
    pc_cols = [f"PC{i}" for i in range(1, n_pcs + 1)]
    labels, _, _ = kmeans_fit(scores[pc_cols].to_numpy(dtype=float), final_k, seed=seed, n_init=300)
    sample_clusters, _, _ = remap_clusters_by_intensity(labels, labels, x_z[POLLUTANT_COLS])
    scores = scores.rename(columns={pc: f"robust_{pc}" for pc in pc_cols})
    return sample_clusters, scores, loadings, explained


def assign_codebook_clusters_from_sample_centroids(
    weights: np.ndarray,
    x_z: pd.DataFrame,
    sample_clusters: np.ndarray,
) -> np.ndarray:
    clusters = sorted(np.unique(sample_clusters))
    centroids = []
    for cluster in clusters:
        centroids.append(x_z.loc[sample_clusters == cluster, POLLUTANT_COLS].mean().to_numpy(dtype=float))
    centroid_arr = np.vstack(centroids)
    dists = ((weights[:, None, :] - centroid_arr[None, :, :]) ** 2).sum(axis=2)
    nearest = np.argmin(dists, axis=1)
    return np.array([clusters[i] for i in nearest], dtype=int)


def cluster_summaries(
    df: pd.DataFrame,
    clean: pd.DataFrame,
    x_z: pd.DataFrame,
    sample_clusters: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    profile_rows = []
    cluster_df = pd.DataFrame({"SOM_cluster": sample_clusters})
    for cluster in sorted(np.unique(sample_clusters)):
        mask = sample_clusters == cluster
        for var in POLLUTANT_COLS:
            raw = pd.to_numeric(df.loc[mask, var], errors="coerce")
            zvals = x_z.loc[mask, var]
            zmean = float(zvals.mean())
            if zmean >= 1.0:
                enrichment = "strongly enriched"
            elif zmean >= 0.5:
                enrichment = "moderately enriched"
            elif zmean <= -0.5:
                enrichment = "depleted"
            else:
                enrichment = "near average"
            rows.append(
                {
                    "SOM_cluster": int(cluster),
                    "variable": var,
                    "n": int(raw.notna().sum()),
                    "mean": float(raw.mean()),
                    "median": float(raw.median()),
                    "sd": float(raw.std(ddof=1)),
                    "min": float(raw.min()),
                    "max": float(raw.max()),
                    "log10x1_z_mean": zmean,
                    "log10x1_z_median": float(zvals.median()),
                    "enrichment_feature": enrichment,
                }
            )
            profile_rows.append({"SOM_cluster": int(cluster), "variable": var, "z_mean": zmean})
    summary = pd.DataFrame(rows)
    profile = pd.DataFrame(profile_rows)

    meta_rows = []
    for cluster in sorted(np.unique(sample_clusters)):
        mask = sample_clusters == cluster
        row = {"SOM_cluster": int(cluster), "n": int(mask.sum()), "share_percent": float(mask.mean() * 100)}
        for col in ["Longitude", "Latitude", "PH", "DIST_Dump", "DIST_Plant", "DIST_Rood", "Elevation_30m", "Fe_Index_10m", "NDVI_10m", "Slope_30m"]:
            if col in df.columns:
                vals = pd.to_numeric(df.loc[mask, col], errors="coerce")
                row[f"{col}_mean"] = float(vals.mean())
                row[f"{col}_median"] = float(vals.median())
        if "Depth_Category" in df.columns:
            props = df.loc[mask, "Depth_Category"].astype(str).value_counts(normalize=True)
            for depth, prop in props.items():
                row[f"Depth_{depth}_percent"] = float(prop * 100)
        top = (
            profile[profile["SOM_cluster"] == cluster]
            .sort_values("z_mean", ascending=False)
            .head(3)
        )
        row["top_enriched_variables"] = "; ".join([f"{r.variable} ({r.z_mean:.2f})" for r in top.itertuples()])
        meta_rows.append(row)
    meta = pd.DataFrame(meta_rows)
    return summary, profile, meta


def significance_tests(df: pd.DataFrame, sample_clusters: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pair_rows = []
    for var in POLLUTANT_COLS:
        values = np.log10(pd.to_numeric(df[var], errors="coerce").to_numpy(dtype=float) + 1.0)
        h = kruskal_h(values, sample_clusters)
        p = permutation_kw_p(values, sample_clusters, h, seed=55000 + POLLUTANT_COLS.index(var), n_perm=999)
        rows.append({"variable": var, "kruskal_H": h, "permutation_p": p, "test": "Kruskal-Wallis with label permutation"})
        for a, b in combinations(sorted(np.unique(sample_clusters)), 2):
            va = values[sample_clusters == a]
            vb = values[sample_clusters == b]
            u, pu = mann_whitney_p(va, vb)
            pair_rows.append(
                {
                    "variable": var,
                    "cluster_a": int(a),
                    "cluster_b": int(b),
                    "mann_whitney_U": u,
                    "normal_approx_p": pu,
                    "median_a": float(np.median(va)),
                    "median_b": float(np.median(vb)),
                }
            )
    sig = pd.DataFrame(rows)
    sig["fdr_q"] = fdr_bh(sig["permutation_p"])
    pair = pd.DataFrame(pair_rows)
    pair["fdr_q"] = fdr_bh(pair["normal_approx_p"])
    return sig, pair


def sensitivity_analysis(
    x_z: pd.DataFrame,
    outlier_mask: np.ndarray,
    selected_rows: int,
    selected_cols: int,
    final_k: int,
    main_clusters: np.ndarray,
) -> pd.DataFrame:
    keep = ~outlier_mask
    if keep.sum() < max(30, final_k * 10):
        return pd.DataFrame(
            [
                {
                    "analysis": "outlier_removed",
                    "status": "not_run",
                    "reason": "Too few samples would remain after robust outlier removal.",
                    "n_removed": int(outlier_mask.sum()),
                    "n_retained": int(keep.sum()),
                }
            ]
        )
    x_keep = x_z.loc[keep].to_numpy(dtype=float)
    iterations = int(max(6000, min(30000, x_keep.shape[0] * selected_rows * selected_cols * 8)))
    sample_clusterings = []
    metrics_rows = []
    for seed in SEEDS[:5]:
        som = HexSOM(selected_rows, selected_cols, x_keep.shape[1], seed + 33000).fit(x_keep, iterations=iterations)
        metrics = som_metrics(som, x_keep)
        labels, _, _, _ = robust_pca_consistent_clusters(x_z.loc[keep, POLLUTANT_COLS], final_k, seed=seed + 44000)
        sample_clusterings.append(labels)
        metrics_rows.append(metrics)
    aris = [
        adjusted_rand_index(main_clusters[keep], lab)
        for lab in sample_clusterings
    ]
    rows = [
        {
            "analysis": "outlier_removed",
            "status": "run",
            "n_removed": int(outlier_mask.sum()),
            "n_retained": int(keep.sum()),
            "selected_grid": f"{selected_rows}x{selected_cols}",
            "cluster_k": int(final_k),
            "classification_method": FINAL_CLUSTERING_METHOD,
            "ARI_vs_main_mean": float(np.mean(aris)),
            "ARI_vs_main_sd": float(np.std(aris, ddof=1)) if len(aris) > 1 else np.nan,
            "QE_mean": float(np.mean([m["QE"] for m in metrics_rows])),
            "TE_mean": float(np.mean([m["TE"] for m in metrics_rows])),
            "empty_node_ratio_mean": float(np.mean([m["empty_node_ratio"] for m in metrics_rows])),
        }
    ]
    return pd.DataFrame(rows)


def find_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\Arial.ttf",
        r"C:\Windows\Fonts\Helvetica.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ]
    for cand in candidates:
        if Path(cand).exists():
            return cand
    return None


class Canvas:
    def __init__(self, width: int, height: int, bg: str = "#FFFFFF") -> None:
        self.width = width
        self.height = height
        self.bg = bg
        self.svg: List[str] = []
        self.image = Image.new("RGB", (width, height), bg)
        self.draw = ImageDraw.Draw(self.image)
        self.font_path = find_font()
        self.font_cache: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def font(self, size: int):
        size = int(size)
        if size not in self.font_cache:
            if self.font_path:
                self.font_cache[size] = ImageFont.truetype(self.font_path, size=size)
            else:
                self.font_cache[size] = ImageFont.load_default()
        return self.font_cache[size]

    def rect(self, x, y, w, h, fill="#FFFFFF", stroke="#000000", sw=1, opacity=1.0):
        self.svg.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity:.3f}"/>'
        )
        pil_fill = None if fill == "none" else fill
        pil_stroke = None if sw <= 0 or stroke == "none" else stroke
        self.draw.rectangle([x, y, x + w, y + h], fill=pil_fill, outline=pil_stroke, width=max(1, int(sw)))

    def line(self, x1, y1, x2, y2, stroke="#000000", sw=1, opacity=1.0):
        self.svg.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity:.3f}"/>'
        )
        self.draw.line([x1, y1, x2, y2], fill=stroke, width=max(1, int(sw)))

    def polygon(self, points, fill="#FFFFFF", stroke="#000000", sw=1, opacity=1.0):
        pts_svg = " ".join([f"{x:.2f},{y:.2f}" for x, y in points])
        self.svg.append(
            f'<polygon points="{pts_svg}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" opacity="{opacity:.3f}"/>'
        )
        self.draw.polygon(points, fill=fill, outline=stroke)
        if sw > 1:
            self.draw.line(points + [points[0]], fill=stroke, width=int(sw))

    def circle(self, x, y, r, fill="#FFFFFF", stroke="#000000", sw=1, opacity=1.0):
        self.svg.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity:.3f}"/>'
        )
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=stroke, width=max(1, int(sw)))

    def text(self, x, y, s, size=28, fill="#000000", anchor="middle", weight="normal", rotate=None):
        safe = html.escape(str(s))
        svg_anchor = {"left": "start", "middle": "middle", "right": "end"}.get(anchor, "middle")
        transform = f' transform="rotate({rotate:.2f} {x:.2f} {y:.2f})"' if rotate else ""
        self.svg.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{svg_anchor}" '
            f'fill="{fill}"{transform}>{safe}</text>'
        )
        font = self.font(size)
        pil_anchor = {"left": "lm", "middle": "mm", "right": "rm"}.get(anchor, "mm")
        if rotate:
            tmp = Image.new("RGBA", (800, 200), (255, 255, 255, 0))
            td = ImageDraw.Draw(tmp)
            td.text((400, 100), str(s), font=font, fill=fill, anchor="mm")
            tmp = tmp.rotate(-rotate, expand=1)
            self.image.paste(tmp, (int(x - tmp.width / 2), int(y - tmp.height / 2)), tmp)
        else:
            self.draw.text((x, y), str(s), font=font, fill=fill, anchor=pil_anchor)

    def save(self, pathstem: Path) -> None:
        svg_path = pathstem.with_suffix(".svg")
        tiff_path = pathstem.with_suffix(".tiff")
        pdf_path = pathstem.with_suffix(".pdf")
        svg_text = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">\n'
            f'<rect width="100%" height="100%" fill="{self.bg}"/>\n'
            + "\n".join(self.svg)
            + "\n</svg>\n"
        )
        svg_path.write_text(svg_text, encoding="utf-8")
        self.image.save(tiff_path, dpi=(600, 600), compression="tiff_lzw")
        self.image.save(pdf_path, "PDF", resolution=600.0)


def hex_points(cx: float, cy: float, r: float) -> List[Tuple[float, float]]:
    return [
        (cx + r * math.cos(math.radians(30 + 60 * i)), cy + r * math.sin(math.radians(30 + 60 * i)))
        for i in range(6)
    ]


def scale_hex_coords(coords: np.ndarray, left: float, top: float, width: float, height: float) -> Tuple[np.ndarray, float]:
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    span_x = max(xmax - xmin, 1e-9)
    span_y = max(ymax - ymin, 1e-9)
    scale = min(width / (span_x + 1.8), height / (span_y + 1.8))
    centers = np.column_stack(
        [
            left + width / 2 + (coords[:, 0] - (xmin + xmax) / 2) * scale,
            top + height / 2 + (coords[:, 1] - (ymin + ymax) / 2) * scale,
        ]
    )
    return centers, scale * 0.48


def draw_colorbar(
    canvas: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    vmin: float,
    vmax: float,
    label: str,
    stops=VIRIDIS_STOPS,
):
    steps = 80
    for i in range(steps):
        t = i / (steps - 1)
        color = interpolate_color(stops, t)
        canvas.rect(x + i * w / steps, y, w / steps + 1, h, fill=color, stroke=color, sw=0)
    canvas.rect(x, y, w, h, fill="none", stroke="#444444", sw=1)
    canvas.text(x, y + h + 28, f"{vmin:.2f}", size=22, fill="#222222", anchor="left")
    canvas.text(x + w, y + h + 28, f"{vmax:.2f}", size=22, fill="#222222", anchor="right")
    canvas.text(x + w / 2, y - 20, label, size=24, fill="#222222", anchor="middle")


def draw_hex_map(
    values: np.ndarray,
    coords: np.ndarray,
    title: str,
    pathstem: Path,
    label: str,
    stops=VIRIDIS_STOPS,
    categorical: bool = False,
    category_colors: Dict[int, str] | None = None,
    annotations: Sequence[str] | None = None,
    hits: Sequence[int] | None = None,
):
    canvas = Canvas(2400, 1800)
    canvas.text(120, 95, title, size=50, fill="#111111", anchor="left", weight="bold")
    centers, radius = scale_hex_coords(coords, 180, 180, 1550, 1300)
    if categorical:
        colors = [category_colors[int(v)] for v in values]
    else:
        vmin, vmax = float(np.nanmin(values)), float(np.nanmax(values))
        colors = [value_to_color(float(v), vmin, vmax, stops) for v in values]
    for i, (cx, cy) in enumerate(centers):
        stroke = "#FFFFFF" if not categorical else "#333333"
        canvas.polygon(hex_points(cx, cy, radius), fill=colors[i], stroke=stroke, sw=3 if not categorical else 2)
        if annotations is not None:
            canvas.text(cx, cy + 1, annotations[i], size=28, fill="#111111", anchor="middle")
        elif hits is not None and hits[i] > 0:
            canvas.text(cx, cy + 1, str(int(hits[i])), size=26, fill="#111111", anchor="middle")
    if categorical and category_colors:
        x0, y0 = 1800, 320
        canvas.text(x0, y0 - 70, label, size=32, fill="#222222", anchor="left", weight="bold")
        for j, (cat, color) in enumerate(sorted(category_colors.items())):
            canvas.rect(x0, y0 + j * 70, 42, 42, fill=color, stroke="#333333", sw=1)
            canvas.text(x0 + 65, y0 + j * 70 + 21, f"Cluster {cat}", size=30, fill="#222222", anchor="left")
    else:
        draw_colorbar(canvas, 1780, 360, 420, 42, float(np.nanmin(values)), float(np.nanmax(values)), label, stops=stops)
    footer = "Hexagonal SOM lattice; node numbers denote SOM cluster labels." if categorical else "Hexagonal SOM lattice; numbers denote sample hits where shown."
    canvas.text(120, 1680, footer, size=28, fill="#555555", anchor="left")
    canvas.save(pathstem)


def plot_component_planes(weights: np.ndarray, coords: np.ndarray, variables: Sequence[str], pathstem: Path):
    canvas = Canvas(3600, 2400)
    canvas.text(120, 90, "SOM Component Planes", size=54, fill="#111111", anchor="left", weight="bold")
    ncols, nrows = 4, 2
    panel_w, panel_h = 820, 960
    left0, top0 = 120, 180
    for idx, var in enumerate(variables):
        row = idx // ncols
        col = idx % ncols
        left = left0 + col * 860
        top = top0 + row * 1040
        canvas.text(left, top - 35, var, size=40, fill="#111111", anchor="left", weight="bold")
        vals = weights[:, idx]
        vmin, vmax = float(vals.min()), float(vals.max())
        centers, radius = scale_hex_coords(coords, left + 20, top + 20, panel_w - 120, panel_h - 180)
        for i, (cx, cy) in enumerate(centers):
            color = value_to_color(vals[i], vmin, vmax, CIVIDIS_STOPS)
            canvas.polygon(hex_points(cx, cy, radius), fill=color, stroke="#FFFFFF", sw=2)
        draw_colorbar(canvas, left + 90, top + panel_h - 100, 460, 30, vmin, vmax, "z(log10[x+1])", CIVIDIS_STOPS)
    canvas.save(pathstem)


def plot_sample_depth_grid(
    coords: np.ndarray,
    bmu: np.ndarray,
    depths: Sequence[str],
    pathstem: Path,
):
    canvas = Canvas(2400, 1800)
    canvas.text(120, 95, "Samples on SOM Grid by Depth", size=50, fill="#111111", anchor="left", weight="bold")
    centers, radius = scale_hex_coords(coords, 180, 180, 1550, 1300)
    for cx, cy in centers:
        canvas.polygon(hex_points(cx, cy, radius), fill="#F7F7F7", stroke="#BBBBBB", sw=2)
    cats = sorted(pd.Series(depths).astype(str).unique())
    colors = {cat: OKABE_ITO[i % len(OKABE_ITO)] for i, cat in enumerate(cats)}
    rng = np.random.default_rng(123)
    for i, node in enumerate(bmu):
        cx, cy = centers[node]
        angle = rng.uniform(0, 2 * math.pi)
        rr = rng.uniform(0, radius * 0.55)
        x = cx + rr * math.cos(angle)
        y = cy + rr * math.sin(angle)
        canvas.circle(x, y, 9, fill=colors[str(depths[i])], stroke="#FFFFFF", sw=2, opacity=0.85)
    x0, y0 = 1800, 320
    canvas.text(x0, y0 - 70, "Depth", size=32, fill="#222222", anchor="left", weight="bold")
    for j, cat in enumerate(cats):
        canvas.circle(x0 + 20, y0 + j * 70 + 18, 18, fill=colors[cat], stroke="#333333", sw=1)
        canvas.text(x0 + 65, y0 + j * 70 + 18, cat, size=30, fill="#222222", anchor="left")
    canvas.save(pathstem)


def plot_heatmap(
    matrix: pd.DataFrame,
    title: str,
    pathstem: Path,
    vmin: float = -2.0,
    vmax: float = 2.0,
):
    rows = list(matrix.index)
    cols = list(matrix.columns)
    canvas = Canvas(2600, 1500)
    canvas.text(120, 90, title, size=50, fill="#111111", anchor="left", weight="bold")
    left, top = 330, 210
    cell_w = min(210, 1700 / max(1, len(cols)))
    cell_h = min(145, 850 / max(1, len(rows)))
    for j, col in enumerate(cols):
        canvas.text(left + j * cell_w + cell_w / 2, top - 45, col, size=32, fill="#222222", anchor="middle")
    for i, row in enumerate(rows):
        canvas.text(left - 35, top + i * cell_h + cell_h / 2, str(row), size=32, fill="#222222", anchor="right")
        for j, col in enumerate(cols):
            val = float(matrix.loc[row, col])
            color = value_to_color(val, vmin, vmax, DIVERGING_STOPS)
            canvas.rect(left + j * cell_w, top + i * cell_h, cell_w, cell_h, fill=color, stroke="#FFFFFF", sw=3)
            text_color = "#FFFFFF" if abs(val) > 1.2 else "#111111"
            canvas.text(left + j * cell_w + cell_w / 2, top + i * cell_h + cell_h / 2, f"{val:.2f}", size=27, fill=text_color)
    draw_colorbar(canvas, 330, top + len(rows) * cell_h + 140, 720, 42, vmin, vmax, "Cluster mean z-score", DIVERGING_STOPS)
    canvas.text(120, 1360, "Rows are SOM clusters ordered from lower to higher mean pollution intensity.", size=28, fill="#555555", anchor="left")
    canvas.save(pathstem)


def plot_profile_bars(profile: pd.DataFrame, pathstem: Path):
    clusters = sorted(profile["SOM_cluster"].unique())
    variables = POLLUTANT_COLS
    canvas = Canvas(3000, 1900)
    canvas.text(120, 95, "Cluster Standardized Profiles", size=50, fill="#111111", anchor="left", weight="bold")
    left, top, width, height = 190, 230, 2500, 1200
    y_min, y_max = -2.5, 2.5
    canvas.line(left, top + height * (y_max / (y_max - y_min)), left + width, top + height * (y_max / (y_max - y_min)), stroke="#888888", sw=2)
    for yv in [-2, -1, 0, 1, 2]:
        y = top + (y_max - yv) / (y_max - y_min) * height
        canvas.line(left, y, left + width, y, stroke="#E5E5E5", sw=1)
        canvas.text(left - 20, y, str(yv), size=28, fill="#555555", anchor="right")
    group_w = width / len(variables)
    bar_w = group_w / (len(clusters) + 1)
    for j, var in enumerate(variables):
        x_center = left + j * group_w + group_w / 2
        canvas.text(x_center, top + height + 70, var, size=32, fill="#222222", anchor="middle")
        for cidx, cluster in enumerate(clusters):
            val = float(profile[(profile["SOM_cluster"] == cluster) & (profile["variable"] == var)]["z_mean"].iloc[0])
            x = left + j * group_w + (cidx + 0.5) * bar_w
            y0 = top + (y_max - 0) / (y_max - y_min) * height
            y1 = top + (y_max - val) / (y_max - y_min) * height
            canvas.rect(x, min(y0, y1), bar_w * 0.82, abs(y1 - y0), fill=OKABE_ITO[(cluster - 1) % len(OKABE_ITO)], stroke="#FFFFFF", sw=1)
    canvas.text(left + width / 2, top + height + 140, "Variables", size=34, fill="#222222", anchor="middle")
    canvas.text(70, top + height / 2, "Mean z(log10[x+1])", size=34, fill="#222222", anchor="middle", rotate=-90)
    x0, y0 = 2240, 145
    for i, cluster in enumerate(clusters):
        canvas.rect(x0 + i * 170, y0, 38, 38, fill=OKABE_ITO[(cluster - 1) % len(OKABE_ITO)], stroke="#333333", sw=1)
        canvas.text(x0 + i * 170 + 52, y0 + 19, f"C{cluster}", size=30, fill="#222222", anchor="left")
    canvas.save(pathstem)


def plot_spatial(df: pd.DataFrame, sample_clusters: np.ndarray, pathstem: Path):
    canvas = Canvas(2400, 1800)
    canvas.text(120, 95, "Spatial Distribution of SOM Clusters", size=50, fill="#111111", anchor="left", weight="bold")
    lon = pd.to_numeric(df["Longitude"], errors="coerce").to_numpy(dtype=float)
    lat = pd.to_numeric(df["Latitude"], errors="coerce").to_numpy(dtype=float)
    left, top, width, height = 260, 210, 1700, 1250
    xmin, xmax = np.nanmin(lon), np.nanmax(lon)
    ymin, ymax = np.nanmin(lat), np.nanmax(lat)
    padx = (xmax - xmin) * 0.05 or 0.01
    pady = (ymax - ymin) * 0.05 or 0.01
    xmin, xmax = xmin - padx, xmax + padx
    ymin, ymax = ymin - pady, ymax + pady
    canvas.rect(left, top, width, height, fill="#FFFFFF", stroke="#222222", sw=2)
    for t in np.linspace(0, 1, 6):
        x = left + t * width
        y = top + (1 - t) * height
        canvas.line(x, top, x, top + height, stroke="#E6E6E6", sw=1)
        canvas.line(left, y, left + width, y, stroke="#E6E6E6", sw=1)
        canvas.text(x, top + height + 42, f"{xmin + t * (xmax - xmin):.3f}", size=24, fill="#444444")
        canvas.text(left - 35, y, f"{ymin + t * (ymax - ymin):.3f}", size=24, fill="#444444", anchor="right")
    for xval, yval, cluster in zip(lon, lat, sample_clusters):
        x = left + (xval - xmin) / (xmax - xmin) * width
        y = top + height - (yval - ymin) / (ymax - ymin) * height
        canvas.circle(x, y, 15, fill=OKABE_ITO[(int(cluster) - 1) % len(OKABE_ITO)], stroke="#FFFFFF", sw=2)
    canvas.text(left + width / 2, top + height + 95, "Longitude", size=32, fill="#222222")
    canvas.text(70, top + height / 2, "Latitude", size=32, fill="#222222", rotate=-90)
    x0, y0 = 2030, 320
    canvas.text(x0, y0 - 70, "Cluster", size=32, fill="#222222", anchor="left", weight="bold")
    for i, cluster in enumerate(sorted(np.unique(sample_clusters))):
        canvas.circle(x0 + 20, y0 + i * 70 + 18, 18, fill=OKABE_ITO[(int(cluster) - 1) % len(OKABE_ITO)], stroke="#333333", sw=1)
        canvas.text(x0 + 65, y0 + i * 70 + 18, f"C{cluster}", size=30, fill="#222222", anchor="left")
    canvas.save(pathstem)


def plot_correlation(corr: pd.DataFrame, pathstem: Path):
    canvas = Canvas(2100, 1850)
    canvas.text(120, 90, "Spearman Correlation among Metals", size=50, fill="#111111", anchor="left", weight="bold")
    vars_ = list(corr.columns)
    left, top = 320, 210
    cell = 150
    for i, var in enumerate(vars_):
        canvas.text(left - 35, top + i * cell + cell / 2, var, size=30, fill="#222222", anchor="right")
        canvas.text(left + i * cell + cell / 2, top - 45, var, size=30, fill="#222222")
    for i, row in enumerate(vars_):
        for j, col in enumerate(vars_):
            val = float(corr.loc[row, col])
            color = value_to_color(val, -1.0, 1.0, DIVERGING_STOPS)
            canvas.rect(left + j * cell, top + i * cell, cell, cell, fill=color, stroke="#FFFFFF", sw=3)
            text_color = "#FFFFFF" if abs(val) > 0.65 else "#111111"
            canvas.text(left + j * cell + cell / 2, top + i * cell + cell / 2, f"{val:.2f}", size=26, fill=text_color)
    draw_colorbar(canvas, left, top + len(vars_) * cell + 120, 650, 40, -1.0, 1.0, "Spearman r", DIVERGING_STOPS)
    canvas.save(pathstem)


def plot_model_quality(summary: pd.DataFrame, pathstem: Path):
    canvas = Canvas(2600, 1700)
    canvas.text(120, 90, "SOM Grid Search Quality", size=50, fill="#111111", anchor="left", weight="bold")
    grids = summary["grid"].tolist()
    left, top, width, height = 220, 230, 2100, 1050
    qe = summary["QE_mean"].to_numpy()
    te = summary["TE_mean"].to_numpy()
    x_positions = np.linspace(left + 120, left + width - 120, len(grids))
    for yfrac in np.linspace(0, 1, 6):
        y = top + yfrac * height
        canvas.line(left, y, left + width, y, stroke="#E6E6E6", sw=1)
    qmin, qmax = float(qe.min() * 0.95), float(qe.max() * 1.05)
    tmin, tmax = 0.0, max(0.05, float(te.max() * 1.15))
    prev_q = prev_t = None
    for i, grid in enumerate(grids):
        x = x_positions[i]
        yq = top + height - (qe[i] - qmin) / (qmax - qmin) * height
        yt = top + height - (te[i] - tmin) / (tmax - tmin) * height
        if prev_q:
            canvas.line(prev_q[0], prev_q[1], x, yq, stroke=OKABE_ITO[0], sw=5)
            canvas.line(prev_t[0], prev_t[1], x, yt, stroke=OKABE_ITO[1], sw=5)
        canvas.circle(x, yq, 16, fill=OKABE_ITO[0], stroke="#FFFFFF", sw=2)
        canvas.circle(x, yt, 16, fill=OKABE_ITO[1], stroke="#FFFFFF", sw=2)
        canvas.text(x, top + height + 50, grid, size=28, fill="#222222")
        if bool(summary.iloc[i]["selected_final_grid"]):
            canvas.text(x, top + height + 95, "selected", size=24, fill="#B2182B")
        prev_q, prev_t = (x, yq), (x, yt)
    canvas.text(left + width / 2, top + height + 145, "SOM grid", size=32, fill="#222222")
    canvas.text(85, top + height / 2, "Scaled metric value", size=32, fill="#222222", rotate=-90)
    canvas.rect(1840, 165, 38, 38, fill=OKABE_ITO[0], stroke="#333333", sw=1)
    canvas.text(1895, 184, "Quantization error", size=28, fill="#222222", anchor="left")
    canvas.rect(1840, 220, 38, 38, fill=OKABE_ITO[1], stroke="#333333", sw=1)
    canvas.text(1895, 239, "Topographic error", size=28, fill="#222222", anchor="left")
    canvas.text(left, top + height + 220, "QE and TE are plotted on separate min-max scales for visual comparison; exact values are in som_model_quality.csv.", size=26, fill="#555555", anchor="left")
    canvas.save(pathstem)


def plot_cluster_validation(val: pd.DataFrame, pathstem: Path):
    canvas = Canvas(2600, 1700)
    canvas.text(120, 90, "SOM Node Cluster Validation", size=50, fill="#111111", anchor="left", weight="bold")
    metrics = ["silhouette", "davies_bouldin", "calinski_harabasz", "gap"]
    labels = ["Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Gap"]
    left0, top0 = 180, 230
    panel_w, panel_h = 1050, 520
    for idx, (metric, lab) in enumerate(zip(metrics, labels)):
        col = idx % 2
        row = idx // 2
        left = left0 + col * 1210
        top = top0 + row * 670
        canvas.text(left, top - 35, lab, size=34, fill="#111111", anchor="left", weight="bold")
        xvals = val["k"].to_numpy()
        yvals = val[metric].to_numpy(dtype=float)
        ymin, ymax = float(np.nanmin(yvals)), float(np.nanmax(yvals))
        pad = (ymax - ymin) * 0.1 or 0.1
        ymin, ymax = ymin - pad, ymax + pad
        canvas.rect(left, top, panel_w, panel_h, fill="#FFFFFF", stroke="#222222", sw=2)
        prev = None
        for xk, yv, selected in zip(xvals, yvals, val["selected_k"]):
            x = left + (xk - xvals.min()) / (xvals.max() - xvals.min()) * (panel_w - 120) + 60
            y = top + panel_h - (yv - ymin) / (ymax - ymin) * (panel_h - 90) - 45
            if prev:
                canvas.line(prev[0], prev[1], x, y, stroke=OKABE_ITO[0], sw=4)
            canvas.circle(x, y, 14 if not selected else 22, fill=OKABE_ITO[1] if selected else OKABE_ITO[0], stroke="#FFFFFF", sw=2)
            canvas.text(x, top + panel_h + 35, str(int(xk)), size=24, fill="#333333")
            prev = (x, y)
    canvas.save(pathstem)


def top_pca_text(loading_df: pd.DataFrame, exp_df: pd.DataFrame, n_pc: int = 3) -> List[str]:
    lines = []
    for i in range(n_pc):
        pc = f"PC{i+1}"
        if pc not in loading_df.columns:
            continue
        top = loading_df[["variable", pc]].copy()
        top["abs_loading"] = top[pc].abs()
        top = top.sort_values("abs_loading", ascending=False).head(3)
        var_text = ", ".join([f"{r.variable}({r[pc]:.2f})" for _, r in top.iterrows()])
        ev = float(exp_df.loc[exp_df["PC"] == pc, "explained_variance_ratio"].iloc[0] * 100)
        lines.append(f"{pc} 解释 {ev:.1f}% 方差，主要载荷变量为 {var_text}。")
    return lines


def make_cluster_interpretation(
    cluster_summary: pd.DataFrame,
    metadata_summary: pd.DataFrame,
    sig: pd.DataFrame,
) -> List[str]:
    paragraphs = []
    global_sig = set(sig.loc[sig["fdr_q"] < 0.05, "variable"])
    for cluster in sorted(cluster_summary["SOM_cluster"].unique()):
        sub = cluster_summary[cluster_summary["SOM_cluster"] == cluster].copy()
        sub = sub.sort_values("log10x1_z_mean", ascending=False)
        meta = metadata_summary[metadata_summary["SOM_cluster"] == cluster].iloc[0]
        n = int(meta["n"])
        share = float(meta["share_percent"])
        enriched = sub[sub["log10x1_z_mean"] >= 0.5]
        depleted = sub[sub["log10x1_z_mean"] <= -0.5]
        top = sub.head(3)
        top_text = "、".join([f"{r.variable}（z={r.log10x1_z_mean:.2f}）" for r in top.itertuples()])
        enriched_text = "、".join(enriched["variable"].tolist()) if not enriched.empty else "无明显高于总体均值的元素"
        depleted_text = "、".join(depleted["variable"].tolist()) if not depleted.empty else "无明显低值元素"
        sig_text = "、".join([v for v in top["variable"].tolist() if v in global_sig]) or "主要元素差异经 FDR 校正后不完全显著"
        source_note = []
        metals = set(enriched["variable"])
        if metals & {"Cd", "Pb", "Zn"}:
            source_note.append("Cd/Pb/Zn 同步偏高通常提示矿冶、工业堆场、交通沉降或复合人为输入，需要结合距离和空间图验证")
        if metals & {"Cu"}:
            source_note.append("Cu 偏高可能与工业活动、交通磨损或农业投入有关，但 APCS-MLR 中 Cu 拟合较弱，应谨慎解释")
        if metals & {"Cr", "Ni", "As"} and not (metals & {"Cd", "Pb", "Zn"}):
            source_note.append("Cr/Ni/As 组合更可能包含自然母质、地质背景或自然-人为混合过程")
        if metals & {"Hg"}:
            source_note.append("Hg 偏高可能涉及大气沉降、燃煤/工业活动或局地人为扰动")
        if not source_note:
            source_note.append("该类整体接近或低于均值，更接近背景型或低污染样品")
        dist_note = ""
        if "DIST_Dump_median" in meta.index and np.isfinite(meta["DIST_Dump_median"]):
            dist_note = f"该类样品至矿区/堆场距离中位数为 {meta['DIST_Dump_median']:.0f} m，至厂区距离中位数为 {meta.get('DIST_Plant_median', np.nan):.0f} m。"
        paragraphs.append(
            f"Cluster {cluster} 包含 {n} 个样品（{share:.1f}%）。其标准化均值最高的元素为 {top_text}；"
            f"富集特征为 {enriched_text}，相对低值元素为 {depleted_text}。差异检验方面，{sig_text}。"
            f"{dist_note} 综合判断：{'；'.join(source_note)}。该解释应与空间分布、PCA 载荷和 APCS-MLR 定量源贡献共同使用，不能单独作为源贡献百分比。"
        )
    return paragraphs


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int = 12, float_fmt: str = ".3f") -> str:
    use = df.head(max_rows).copy()
    for col in use.columns:
        if pd.api.types.is_float_dtype(use[col]):
            use[col] = use[col].map(lambda x: "" if pd.isna(x) else format(float(x), float_fmt))
    headers = [str(c) for c in use.columns]
    body = []
    for _, row in use.iterrows():
        body.append(["" if pd.isna(v) else str(v) for v in row.tolist()])
    widths = []
    for i, header in enumerate(headers):
        vals = [r[i] for r in body]
        widths.append(max([len(header)] + [len(v) for v in vals]))

    def fmt_row(vals: Sequence[str]) -> str:
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    lines = [fmt_row(headers), "| " + " | ".join("-" * w for w in widths) + " |"]
    lines.extend(fmt_row(r) for r in body)
    if len(df) > max_rows:
        lines.append(f"\n仅显示前 {max_rows} 行，完整表格见对应 CSV 文件。")
    return "\n".join(lines)


def write_report(
    df: pd.DataFrame,
    qc: pd.DataFrame,
    quality_summary: pd.DataFrame,
    validation: pd.DataFrame,
    cluster_summary: pd.DataFrame,
    metadata_summary: pd.DataFrame,
    sig: pd.DataFrame,
    pca_exp: pd.DataFrame,
    pca_loadings: pd.DataFrame,
    sensitivity: pd.DataFrame,
    selected_model: Dict,
    final_k: int,
    transform_params: pd.DataFrame,
) -> None:
    selected = quality_summary.loc[quality_summary["selected_final_grid"]].iloc[0]
    final_row = validation.loc[validation["k"] == final_k].iloc[0]
    auto_k = final_k
    if "auto_selected_k" in validation.columns and validation["auto_selected_k"].any():
        auto_k = int(validation.loc[validation["auto_selected_k"], "k"].iloc[0])
    pca_lines = top_pca_text(pca_loadings, pca_exp)
    interpretations = make_cluster_interpretation(cluster_summary, metadata_summary, sig)
    lod_note = "未发现以 <LOD、ND、BDL 等形式编码的低于检出限数据；因此未进行 LOD/2 或 LOD/sqrt(2) 替换。"
    if qc["below_lod_or_nd_count"].sum() > 0:
        lod_note = "检测到显式低于检出限/ND 编码；本脚本会在进入数值分析前保留审计记录，建议按 LOD/sqrt(2) 规则替换后重跑。"
    report = []
    report.append("# SOM 自组织映射神经网络分析报告\n")
    report.append("## 1. 数据与变量口径\n")
    report.append(
        f"数据文件为 `{INPUT_CSV}`，共 {len(df)} 个样品。每一行视为一个样品；`Sample_ID` 为样品编号，"
        "`Depth_Category`、经纬度、距离、地形和遥感变量作为分组或解释信息。主 SOM 输入变量限定为 "
        f"{', '.join(POLLUTANT_COLS)} 八个重金属元素。`PH` 和空间/环境协变量未进入主 SOM，以保持与前序 APCS-MLR 污染物矩阵一致。\n"
    )
    report.append("## 2. 数据质检与预处理\n")
    report.append(
        f"缺失值、非数值列、重复样品和显式低于检出限编码均已检查。{lod_note} "
        "原始表未提供单位元数据，因此本分析假定同一元素列内部单位一致；正式投稿前仍需在方法或补充材料中确认单位来源。\n"
    )
    duplicate_ids = int(df["Sample_ID"].duplicated().sum()) if "Sample_ID" in df.columns else 0
    duplicate_rows = int(df.duplicated().sum())
    report.append(f"重复检查：重复 `Sample_ID` 数为 {duplicate_ids}，完全重复行数为 {duplicate_rows}。\n")
    report.append("污染物变量描述性统计与 SOM 纳入判断见 `variable_quality_control.csv`。摘要如下：\n\n")
    report.append(dataframe_to_markdown(qc[qc["variable"].isin(POLLUTANT_COLS)][["variable", "mean", "sd", "median", "cv", "skewness", "kurtosis_excess", "iqr_outlier_n", "log10x1_recommended", "include_primary_SOM"]], max_rows=20))
    report.append(
        "\n\n多数金属呈右偏分布，且 Cd、Pb、Zn 等变量极端值明显。为降低极端高值对 SOM 欧氏距离的支配作用，"
        "主分析采用 `log10(x+1)` 转换后进行 z-score 标准化。异常值不在主分析中删除；同时使用 robust z-score "
        "标记极端样品，并完成剔除极端样品后的敏感性分析。\n"
    )
    report.append("标准化参数见 `som_preprocessing_parameters.csv`：\n\n")
    report.append(dataframe_to_markdown(transform_params, max_rows=20))
    report.append("\n\n## 3. SOM 方法与参数选择\n")
    report.append(
        "SOM 输入矩阵为八个金属的 `log10(x+1)` 转换值经 z-score 标准化后的矩阵。网络采用 hexagonal topology，"
        "Gaussian neighborhood function，在线学习率从 0.45 指数衰减至 0.03，邻域半径由网格尺度的一半衰减至 0.75。"
        "网格候选包括 3x3、4x4、5x5、6x6、7x7、8x8 和 8x9；每个网格使用多个随机种子重复训练。"
        "经验公式 5*sqrt(N) 给出的节点数约为 "
        f"{5 * math.sqrt(len(df)):.1f}，但考虑环境样品量有限和空节点比例，最终选择不只依据 QE 最小，而综合 QE、TE、解释方差、空节点、最大命中比例和随机种子一致性。\n"
    )
    report.append("网格搜索摘要如下，完整结果见 `som_model_quality.csv` 和 `som_model_quality_by_seed.csv`：\n\n")
    report.append(dataframe_to_markdown(quality_summary[["grid", "n_nodes", "QE_mean", "TE_mean", "explained_variance_mean", "empty_node_ratio_mean", "max_hit_share_mean", "seed_ARI_mean", "selection_score", "selected_final_grid"]], max_rows=20))
    report.append(
        f"\n\n最终 SOM 网格为 {selected['grid']}，代表性随机种子为 {selected_model['seed']}。"
        "代表性模型选择的是所选网格内 QE、TE 和空节点比例接近多种子中位数的一次训练，而不是单纯挑选 QE 最低的一次。\n"
    )
    report.append("## 4. SOM 分类与验证\n")
    report.append(
        "先基于最终 SOM codebook vectors 评估 k=2 到 k=8 的节点聚类质量，作为聚类数和拓扑可分性的诊断；"
        "同时考虑后续 APCS-MLR 需要与 PCA/APCS 因子空间保持一致，最终样品分类 `SOM_cluster` 采用稳健 PCA 一致型方案："
        f"将 `log10(x+1)` 后的 z-score 在 ±{PCA_CLUSTER_CLIP_Z} 范围内截尾，仅用于分类计算，不改变原始浓度和 SOM 输入；"
        f"再基于前 {PCA_CLUSTER_N_PCS} 个稳健 PCA 得分进行 k={final_k} 聚类。"
        "节点聚类图中的节点类别由样品簇中心反投影到 SOM codebook vectors，用于展示该统一分类在 SOM 拓扑上的位置。"
        "聚类编号按样品平均污染强度由低到高重排。\n\n"
    )
    validation_cols = ["k", "silhouette", "davies_bouldin", "calinski_harabasz", "gap", "gap_se", "min_sample_cluster_share", "cluster_selection_score"]
    if "auto_selected_k" in validation.columns:
        validation_cols.append("auto_selected_k")
    validation_cols.append("selected_k")
    report.append(dataframe_to_markdown(validation[validation_cols], max_rows=20))
    if auto_k != final_k:
        report.append(
            f"\n\n自动综合评分倾向 k={auto_k}，表示该数据在粗尺度上可分为背景/一般样品与强富集热点两大类。"
            f"但 k={final_k} 的最小样品占比为 {float(final_row['min_sample_cluster_share']) * 100:.1f}%，"
            "兼顾了统计稳定性、类别规模和污染类型解释性。"
            f"因此本轮按论文解释性、避免过小类别以及后续 APCS-MLR 对接需求，最终固定 SOM 聚类数为 k={final_k}；"
            "`auto_selected_k` 记录自动统计推荐，`selected_k` 记录最终采用方案。\n"
        )
    else:
        report.append(f"\n\n综合验证指标与可解释性，最终 SOM 聚类数为 k={final_k}。\n")
    report.append("## 5. SOM 聚类污染特征解释\n")
    for para in interpretations:
        report.append(f"\n{para}\n")
    report.append("\n聚类统计表见 `som_cluster_summary.csv`，显著性检验见 `som_cluster_significance.csv` 和 `som_pairwise_tests.csv`。\n")
    report.append("## 6. 与相关性、PCA、APCS-MLR 和空间结果的交叉验证\n")
    report.append("相关性热图使用 Spearman 相关系数，见补充图 `supp_correlation_heatmap.*`。PCA 基于与 SOM 相同的标准化矩阵，主要结果为：\n")
    for line in pca_lines:
        report.append(f"- {line}\n")
    report.append(
        "\nAPCS-MLR 方面，本目录已有 `apcs_mlr_quality_metrics.csv` 仅提供各金属拟合质量，并未提供逐样品源贡献矩阵；"
        "因此本 SOM 报告不能逐样品计算 SOM 聚类与 APCS 源贡献的相关。根据既有质量审查记录，APCS-MLR 的解释口径大致包括 "
        "Zn-Cd-Pb 型复合人为源、Ni-Cr-As 型自然/混合源，以及 Hg-As-Cu 型过程，但 Cu 的 APCS-MLR 拟合较弱，解释需保守。"
        "SOM 的作用是识别样品组合模式和污染类型，APCS-MLR 的作用是定量源贡献；正式源解析仍应基于原始浓度矩阵重跑 APCS-MLR，"
        "而不是把 SOM 输出直接作为 APCS-MLR 输入。\n"
    )
    report.append(
        "空间交叉验证使用经纬度绘制 SOM 聚类空间分布图，见 `main_spatial_cluster_distribution.*`。"
        "本数据未提供季节、月份或土地利用类型列，因此无法开展季节变化或土地利用分层检验；深度分组已在 SOM 网格样品分布图中展示。\n"
    )
    report.append("## 7. 异常值敏感性\n")
    report.append(dataframe_to_markdown(sensitivity, max_rows=10))
    report.append(
        "\n\n主分析保留异常值，因为这些高值本身可能是污染热点或源解析关键信号。敏感性分析仅用于判断聚类结构是否完全由极端样品驱动；"
        "若 ARI 偏低，应在论文讨论中明确说明高浓度样品对 SOM 拓扑和类别划分具有实质影响。\n"
    )
    report.append("## 8. 局限性\n")
    report.append(
        "1. 原始表未提供检出限和单位字段，低于检出限处理只能基于显式文本编码审计。\n"
        "2. Clean 数据中没有逐样品 APCS-MLR 源贡献、季节、月份或土地利用类型，因此这些交叉验证只能部分完成。\n"
        "3. SOM 是无监督模式识别方法，聚类不等同于定量源贡献；源贡献比例仍需 APCS-MLR、PMF 或约束回归等模型支持。\n"
        "4. 极端高值可能代表真实污染热点，也可能来自局地扰动或测量误差；本报告不删除异常值，但建议结合采样记录复核。\n"
    )
    report.append("## 9. 图题和表题建议\n")
    captions = [
        "图1 SOM U-matrix，显示相邻节点 codebook vectors 的平均距离，颜色越深表示样品模式边界越明显。",
        "图2 SOM hit map，显示各 SOM 节点的样品命中数。",
        "图3 SOM 节点聚类图，节点颜色表示基于 codebook vectors 的最终聚类类别。",
        "图4 八个重金属变量的 SOM component planes，颜色表示标准化 log10(x+1) 权重。",
        "图5 不同深度样品在 SOM 网格上的分布。",
        "图6 SOM 聚类的重金属标准化均值热图。",
        "图7 SOM 聚类标准化污染物组成柱状图。",
        "图8 SOM 聚类的空间分布图。",
        "表1 数据质检与变量纳入 SOM 判断。",
        "表2 SOM 网格搜索与模型质量指标。",
        "表3 SOM 聚类数验证指标。",
        "表4 SOM 聚类污染物统计、富集特征和显著性检验结果。",
    ]
    for cap in captions:
        report.append(f"- {cap}\n")
    report.append("## 10. 最终自检\n")
    checklist = [
        "SOM 输入数据为八个重金属的 log10(x+1)+z-score 矩阵。",
        "标准化参数已输出，clean_data.csv 保留原始值、转换值、z-score 和异常值标记。",
        "网格大小通过经验公式、网格搜索和多随机种子稳定性综合确定。",
        "QE、TE、解释方差、空节点比例和命中均衡性已输出。",
        "聚类数通过 Silhouette、Davies-Bouldin、Calinski-Harabasz、Gap 和簇大小共同选择。",
        "图件使用 viridis/cividis/Okabe-Ito/蓝橙发散配色，未使用 rainbow 或 jet。",
        "结论按实际富集元素解释，并明确 SOM 不等同于 APCS-MLR 定量源贡献。",
        "所有中间表、图件和可复现代码已保存。",
    ]
    for item in checklist:
        report.append(f"- {item}\n")
    (OUTPUT_DIR / "som_analysis_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    df = normalize_input_columns(pd.read_csv(INPUT_CSV))
    missing_cols = [c for c in POLLUTANT_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required pollutant columns: {missing_cols}")

    lod_scan = metadata_lod_scan(INPUT_CSV)
    lod_scan.to_csv(OUTPUT_DIR / "lod_and_non_numeric_scan.csv", index=False, encoding="utf-8-sig")

    qc = compute_qc(df, lod_scan)
    qc.to_csv(OUTPUT_DIR / "variable_quality_control.csv", index=False, encoding="utf-8-sig")

    clean, logged, z, transform_params = standardize_pollutants(df)
    transform_params.to_csv(OUTPUT_DIR / "som_preprocessing_parameters.csv", index=False, encoding="utf-8-sig")
    clean.to_csv(OUTPUT_DIR / "clean_data.csv", index=False, encoding="utf-8-sig")

    x = z[POLLUTANT_COLS].to_numpy(dtype=float)
    quality_by_seed, quality_summary, model_store = run_grid_search(x)
    quality_by_seed.to_csv(OUTPUT_DIR / "som_model_quality_by_seed.csv", index=False, encoding="utf-8-sig")
    quality_summary.to_csv(OUTPUT_DIR / "som_model_quality.csv", index=False, encoding="utf-8-sig")

    selected_model = choose_representative_model(quality_summary, model_store)
    som = selected_model["som"]
    bmu, second, bmu_dist = som.bmu(x)
    hits = np.bincount(bmu, minlength=som.n_nodes)
    validation, cluster_models = validate_clusters(som.weights, bmu, seed=selected_model["seed"])
    validation.to_csv(OUTPUT_DIR / "som_cluster_validation.csv", index=False, encoding="utf-8-sig")
    final_k = int(validation.loc[validation["selected_k"], "k"].iloc[0])
    sample_clusters, robust_pca_scores, robust_pca_loadings, robust_pca_exp = robust_pca_consistent_clusters(
        z[POLLUTANT_COLS],
        final_k,
        seed=selected_model["seed"] + 1200,
    )
    node_clusters = assign_codebook_clusters_from_sample_centroids(som.weights, z[POLLUTANT_COLS], sample_clusters)

    rows = np.array([idx // som.cols for idx in bmu])
    cols = np.array([idx % som.cols for idx in bmu])
    classification = pd.DataFrame(
        {
            "Sample_ID": df["Sample_ID"] if "Sample_ID" in df.columns else np.arange(len(df)) + 1,
            "Depth_Category": df["Depth_Category"] if "Depth_Category" in df.columns else "",
            "Longitude": df["Longitude"] if "Longitude" in df.columns else np.nan,
            "Latitude": df["Latitude"] if "Latitude" in df.columns else np.nan,
            "BMU_node": bmu + 1,
            "BMU_row": rows + 1,
            "BMU_col": cols + 1,
            "BMU_x": som.coords[bmu, 0],
            "BMU_y": som.coords[bmu, 1],
            "BMU_distance": bmu_dist,
            "second_BMU_node": second + 1,
            "SOM_cluster": sample_clusters,
            "extreme_outlier_any": clean["extreme_outlier_any"],
            "extreme_outlier_count": clean["extreme_outlier_count"],
        }
    )
    classification.to_csv(OUTPUT_DIR / "som_sample_classification.csv", index=False, encoding="utf-8-sig")

    codebook = pd.DataFrame(som.weights, columns=[f"codebook_z_{c}" for c in POLLUTANT_COLS])
    codebook.insert(0, "node", np.arange(som.n_nodes) + 1)
    codebook.insert(1, "row", np.arange(som.n_nodes) // som.cols + 1)
    codebook.insert(2, "col", np.arange(som.n_nodes) % som.cols + 1)
    codebook.insert(3, "x_hex", som.coords[:, 0])
    codebook.insert(4, "y_hex", som.coords[:, 1])
    codebook.insert(5, "hits", hits)
    codebook.insert(6, "SOM_cluster", node_clusters)
    codebook.to_csv(OUTPUT_DIR / "som_codebook_vectors.csv", index=False, encoding="utf-8-sig")

    cluster_summary, profile, metadata_summary = cluster_summaries(df, clean, z[POLLUTANT_COLS], sample_clusters)
    cluster_summary.to_csv(OUTPUT_DIR / "som_cluster_summary.csv", index=False, encoding="utf-8-sig")
    profile.to_csv(OUTPUT_DIR / "som_cluster_standardized_profile.csv", index=False, encoding="utf-8-sig")
    metadata_summary.to_csv(OUTPUT_DIR / "som_cluster_metadata_summary.csv", index=False, encoding="utf-8-sig")

    sig, pair = significance_tests(df, sample_clusters)
    sig.to_csv(OUTPUT_DIR / "som_cluster_significance.csv", index=False, encoding="utf-8-sig")
    pair.to_csv(OUTPUT_DIR / "som_pairwise_tests.csv", index=False, encoding="utf-8-sig")

    sensitivity = sensitivity_analysis(
        z[POLLUTANT_COLS],
        clean["extreme_outlier_any"].to_numpy(dtype=bool),
        som.rows,
        som.cols,
        final_k,
        sample_clusters,
    )
    sensitivity.to_csv(OUTPUT_DIR / "som_outlier_sensitivity.csv", index=False, encoding="utf-8-sig")

    pca_loadings, pca_scores, pca_exp = pca_svd(x, POLLUTANT_COLS)
    pca_scores.insert(0, "Sample_ID", classification["Sample_ID"])
    pca_scores["SOM_cluster"] = sample_clusters
    pca_loadings.to_csv(OUTPUT_DIR / "pca_loadings_same_input.csv", index=False, encoding="utf-8-sig")
    pca_scores.to_csv(OUTPUT_DIR / "pca_scores_same_input.csv", index=False, encoding="utf-8-sig")
    pca_exp.to_csv(OUTPUT_DIR / "pca_explained_variance_same_input.csv", index=False, encoding="utf-8-sig")
    robust_pca_scores.insert(0, "Sample_ID", classification["Sample_ID"])
    robust_pca_scores["SOM_cluster"] = sample_clusters
    robust_pca_loadings.to_csv(OUTPUT_DIR / "robust_pca_loadings_for_cluster.csv", index=False, encoding="utf-8-sig")
    robust_pca_scores.to_csv(OUTPUT_DIR / "robust_pca_scores_for_cluster.csv", index=False, encoding="utf-8-sig")
    robust_pca_exp.to_csv(OUTPUT_DIR / "robust_pca_explained_variance_for_cluster.csv", index=False, encoding="utf-8-sig")

    pearson = pd.DataFrame(np.corrcoef(z[POLLUTANT_COLS].to_numpy().T), index=POLLUTANT_COLS, columns=POLLUTANT_COLS)
    ranks = z[POLLUTANT_COLS].rank(axis=0, method="average")
    spearman = pd.DataFrame(np.corrcoef(ranks.to_numpy().T), index=POLLUTANT_COLS, columns=POLLUTANT_COLS)
    pearson.to_csv(OUTPUT_DIR / "correlation_pearson_same_input.csv", encoding="utf-8-sig")
    spearman.to_csv(OUTPUT_DIR / "correlation_spearman_same_input.csv", encoding="utf-8-sig")

    umat = u_matrix(som.weights, som.coords)
    category_colors = {int(c): OKABE_ITO[(int(c) - 1) % len(OKABE_ITO)] for c in sorted(np.unique(node_clusters))}
    draw_hex_map(
        umat,
        som.coords,
        "SOM U-Matrix",
        PRIMARY_FIG_DIR / "main_som_umatrix",
        "Mean neighbor distance",
        stops=VIRIDIS_STOPS,
    )
    draw_hex_map(
        hits.astype(float),
        som.coords,
        "SOM Hit Map",
        PRIMARY_FIG_DIR / "main_som_hit_map",
        "Sample hits",
        stops=CIVIDIS_STOPS,
        hits=hits,
    )
    draw_hex_map(
        node_clusters,
        som.coords,
        "SOM Node Clusters",
        PRIMARY_FIG_DIR / "main_som_cluster_map",
        "SOM cluster",
        categorical=True,
        category_colors=category_colors,
        annotations=[str(int(c)) for c in node_clusters],
    )
    plot_component_planes(som.weights, som.coords, POLLUTANT_COLS, PRIMARY_FIG_DIR / "main_som_component_planes")
    if "Depth_Category" in df.columns:
        plot_sample_depth_grid(som.coords, bmu, df["Depth_Category"].astype(str).tolist(), PRIMARY_FIG_DIR / "main_samples_on_som_by_depth")
    heat = profile.pivot(index="SOM_cluster", columns="variable", values="z_mean").loc[:, POLLUTANT_COLS]
    heat.index = [f"C{idx}" for idx in heat.index]
    plot_heatmap(heat, "Cluster Mean Standardized Metal Levels", PRIMARY_FIG_DIR / "main_cluster_zmean_heatmap")
    plot_profile_bars(profile, PRIMARY_FIG_DIR / "main_cluster_profile_bars")
    if {"Longitude", "Latitude"}.issubset(df.columns):
        plot_spatial(df, sample_clusters, PRIMARY_FIG_DIR / "main_spatial_cluster_distribution")

    plot_correlation(spearman, SUPP_FIG_DIR / "supp_correlation_heatmap")
    plot_model_quality(quality_summary, SUPP_FIG_DIR / "supp_som_grid_quality")
    plot_cluster_validation(validation, SUPP_FIG_DIR / "supp_cluster_validation")

    self_check = pd.DataFrame(
        [
            {"check_item": "SOM input variables", "status": ", ".join(POLLUTANT_COLS)},
            {"check_item": "Transformation", "status": "log10(x+1) followed by z-score"},
            {"check_item": "Selected grid", "status": f"{som.rows}x{som.cols}"},
            {"check_item": "Representative seed", "status": str(selected_model["seed"])},
            {"check_item": "Selected cluster k", "status": f"{final_k} ({FINAL_CLUSTERING_METHOD}; automatic score retained in validation table)"},
            {"check_item": "Classification method", "status": f"Robust PCA-consistent clustering on clipped z-scores (clip=±{PCA_CLUSTER_CLIP_Z}); projected to SOM grid"},
            {"check_item": "Main outputs", "status": "CSV tables, SVG/PDF/TIFF figures, Markdown report, reproducible code"},
            {"check_item": "Color palettes", "status": "viridis/cividis/Okabe-Ito/blue-orange diverging; no rainbow/jet"},
            {"check_item": "APCS-MLR relation", "status": "SOM identifies sample patterns; APCS-MLR should quantify source contributions from concentration matrix"},
        ]
    )
    self_check.to_csv(OUTPUT_DIR / "som_final_self_check.csv", index=False, encoding="utf-8-sig")

    write_report(
        df=df,
        qc=qc,
        quality_summary=quality_summary,
        validation=validation,
        cluster_summary=cluster_summary,
        metadata_summary=metadata_summary,
        sig=sig,
        pca_exp=pca_exp,
        pca_loadings=pca_loadings,
        sensitivity=sensitivity,
        selected_model=selected_model,
        final_k=final_k,
        transform_params=transform_params,
    )

    print("SOM analysis completed.")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Selected SOM grid: {som.rows}x{som.cols}; seed={selected_model['seed']}; k={final_k}")


if __name__ == "__main__":
    main()
