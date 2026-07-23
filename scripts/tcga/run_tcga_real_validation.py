#!/usr/bin/env python
"""Leakage-safe TCGA validation for Survival-SPOT-style score networks.

This script is intentionally conservative for real TCGA data:

* TCGA has no ground-truth causal graph, so no PAG/F1 metrics are reported.
* Cox priors and gene filtering use the training split only.
* Alpha is selected on validation data only.
* Final prognostic metrics are reported on held-out test patients only.

The default engine builds a SPOT-compatible score network from the frozen ML4S
models when possible, and falls back to a train-only correlation score if ML4S
feature generation fails. The actual engine used is written to every result row.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd


def add_repo_to_path(repo_root: Path) -> None:
    repo_root = repo_root.resolve()
    for p in [repo_root, repo_root / "scripts" / "synthetic"]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def stable_seed(*parts: object) -> int:
    payload = "::".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def tcga_patient_id(sample: str) -> str:
    return str(sample).strip()[:12]


def tcga_sample_type(sample: str) -> str:
    parts = str(sample).split("-")
    if len(parts) < 4:
        return ""
    return parts[3][:2]


def is_primary_tumor(sample: str) -> bool:
    return tcga_sample_type(sample) == "01"


def normalize01(matrix: np.ndarray) -> np.ndarray:
    m = np.asarray(matrix, dtype=float).copy()
    m = np.nan_to_num(m, nan=0.0, posinf=0.0, neginf=0.0)
    if m.ndim == 2 and m.shape[0] == m.shape[1]:
        np.fill_diagonal(m, 0.0)
        vals = m[np.triu_indices_from(m, k=1)]
    else:
        vals = m.ravel()
    if vals.size == 0:
        return np.zeros_like(m)
    lo = float(np.nanmin(vals))
    hi = float(np.nanmax(vals))
    if hi > lo:
        m = (m - lo) / (hi - lo)
    else:
        m = np.zeros_like(m)
    if m.ndim == 2 and m.shape[0] == m.shape[1]:
        np.fill_diagonal(m, 0.0)
    return m


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(x, dtype=float) / max(float(temperature), 1e-12)
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    z = z - np.max(z)
    ex = np.exp(z)
    denom = float(np.sum(ex))
    if denom <= 0:
        return np.ones_like(ex) / max(len(ex), 1)
    return ex / denom


def standardize_train_apply(x_train: np.ndarray, x_other: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(x_train, axis=0)
    sd = np.nanstd(x_train, axis=0)
    sd[sd < 1e-8] = 1.0
    return (x_train - mu) / sd, (x_other - mu) / sd, mu, sd


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    num = 0.0
    den = 0.0
    n = len(time)
    for i in range(n):
        for j in range(i + 1, n):
            if time[i] == time[j]:
                continue
            if time[i] < time[j] and event[i] == 1:
                den += 1.0
                if risk[i] > risk[j]:
                    num += 1.0
                elif risk[i] == risk[j]:
                    num += 0.5
            elif time[j] < time[i] and event[j] == 1:
                den += 1.0
                if risk[j] > risk[i]:
                    num += 1.0
                elif risk[i] == risk[j]:
                    num += 0.5
    return float(num / den) if den > 0 else float("nan")


def logrank_test(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> Tuple[float, float]:
    """Return chi-square and p-value for two-group log-rank test."""
    try:
        from scipy.stats import chi2
    except Exception:
        chi2 = None
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    group = np.asarray(group, dtype=int)
    observed = 0.0
    expected = 0.0
    variance = 0.0
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        d = (time == t) & (event == 1)
        n = int(np.sum(at_risk))
        n1 = int(np.sum(at_risk & (group == 1)))
        d_total = int(np.sum(d))
        d1 = int(np.sum(d & (group == 1)))
        if n <= 1:
            continue
        e1 = d_total * n1 / n
        v1 = (n1 / n) * (1.0 - n1 / n) * d_total * (n - d_total) / max(n - 1, 1)
        observed += d1
        expected += e1
        variance += v1
    if variance <= 0:
        return float("nan"), float("nan")
    chisq = float((observed - expected) ** 2 / variance)
    p = float(chi2.sf(chisq, 1)) if chi2 is not None else float("nan")
    return chisq, p


def incidence_hr(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> float:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    group = np.asarray(group, dtype=int)
    e1 = float(np.sum(event[group == 1])) + 0.5
    e0 = float(np.sum(event[group == 0])) + 0.5
    py1 = float(np.sum(time[group == 1])) + 1e-9
    py0 = float(np.sum(time[group == 0])) + 1e-9
    return float((e1 / py1) / (e0 / py0))


def survival_pseudo_score(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    zt = np.log1p(np.asarray(time, dtype=float))
    sd = float(np.nanstd(zt))
    if sd > 1e-8:
        zt = (zt - float(np.nanmean(zt))) / sd
    else:
        zt = zt * 0.0
    return np.asarray(event, dtype=float) - zt


def fallback_cox_like_scores(X: np.ndarray, time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    pseudo = survival_pseudo_score(time, event)
    scores = np.zeros(X.shape[1], dtype=float)
    coefs = np.zeros(X.shape[1], dtype=float)
    for j in range(X.shape[1]):
        x = X[:, j]
        if np.nanstd(x) < 1e-8:
            continue
        c = np.corrcoef(x, pseudo)[0, 1]
        if np.isfinite(c):
            coefs[j] = float(c)
            scores[j] = abs(float(c))
    return scores, coefs, "fallback_survival_correlation"


def lifelines_univariate_scores(X: np.ndarray, time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    try:
        from lifelines import CoxPHFitter
    except Exception as exc:
        scores, coefs, method = fallback_cox_like_scores(X, time, event)
        return scores, coefs, f"{method}; lifelines_unavailable={type(exc).__name__}"

    scores = np.zeros(X.shape[1], dtype=float)
    coefs = np.zeros(X.shape[1], dtype=float)
    ok = 0
    for j in range(X.shape[1]):
        df = pd.DataFrame({"time": time, "event": event.astype(int), "x": X[:, j]})
        try:
            cph = CoxPHFitter(penalizer=0.05)
            cph.fit(df, duration_col="time", event_col="event", show_progress=False)
            row = cph.summary.loc["x"]
            z = float(row.get("z", np.nan))
            coef = float(row.get("coef", np.nan))
            if np.isfinite(z):
                scores[j] = abs(z)
            if np.isfinite(coef):
                coefs[j] = coef
            ok += 1
        except Exception:
            continue
    if ok == 0:
        scores, coefs, method = fallback_cox_like_scores(X, time, event)
        return scores, coefs, f"{method}; lifelines_all_failed"
    return scores, coefs, f"lifelines_coxph_ok={ok}"


def univariate_survival_scores(X: np.ndarray, time: np.ndarray, event: np.ndarray, method: str) -> Tuple[np.ndarray, np.ndarray, str]:
    method = method.lower()
    if method == "fallback":
        return fallback_cox_like_scores(X, time, event)
    if method in {"auto", "lifelines"}:
        return lifelines_univariate_scores(X, time, event)
    raise ValueError(f"Unknown cox method: {method}")


def uses_fallback(method_note: object) -> bool:
    return "fallback" in str(method_note).lower()


def train_val_test_split(meta: pd.DataFrame, seed: int, train_frac: float, val_frac: float) -> Dict[str, List[str]]:
    rng = np.random.default_rng(seed)
    split: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for event_value in [0, 1]:
        patients = meta.loc[meta["event"].astype(int) == event_value, "patient"].to_numpy()
        rng.shuffle(patients)
        n = len(patients)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        split["train"].extend(patients[:n_train])
        split["val"].extend(patients[n_train:n_train + n_val])
        split["test"].extend(patients[n_train + n_val:])
    for key in split:
        split[key] = sorted(split[key])
    return split


def read_survival(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    required = {"sample", "OS.time", "OS"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Survival file missing columns: {sorted(missing)}")
    out = pd.DataFrame({
        "sample": df["sample"].astype(str),
        "patient": df.get("_PATIENT", df["sample"].astype(str).str[:12]).astype(str).str[:12],
        "time": pd.to_numeric(df["OS.time"], errors="coerce"),
        "event": pd.to_numeric(df["OS"], errors="coerce"),
    })
    out = out.dropna(subset=["time", "event"])
    out = out[(out["time"] > 0) & (out["event"].isin([0, 1]))]
    out["event"] = out["event"].astype(int)
    out = out.sort_values(["patient", "sample"]).drop_duplicates("patient", keep="first")
    return out.reset_index(drop=True)


def expression_header(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        return next(csv.reader(f, delimiter="\t"))


def load_gene_symbol_map(path_text: str) -> Dict[str, str]:
    path = Path(path_text)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if not {"ensembl_id", "symbol"}.issubset(df.columns):
        return {}
    out = {}
    for _, row in df.iterrows():
        ensembl = str(row["ensembl_id"]).split(".")[0]
        symbol = str(row["symbol"]).strip()
        if ensembl and symbol and symbol.lower() != "nan":
            out[ensembl] = symbol
    return out


@dataclass
class CohortData:
    cancer: str
    gene_ids: List[str]
    gene_symbols: List[str]
    sample_ids: List[str]
    patients: List[str]
    X: np.ndarray
    time: np.ndarray
    event: np.ndarray
    split: Dict[str, List[str]]
    candidate_pool_size: int
    cox_method_used: str
    cox_scores: np.ndarray
    cox_coefs: np.ndarray


def prepare_cohort(
    cancer_dir: Path,
    out_dir: Path,
    gene_count: int,
    candidate_pool: int,
    seed: int,
    train_frac: float,
    val_frac: float,
    chunksize: int,
    cox_method: str,
    gene_symbol_map: Dict[str, str],
) -> Tuple[CohortData, CohortData]:
    cancer = cancer_dir.name
    expr_files = sorted(cancer_dir.glob("*.star_fpkm.tsv"))
    surv_files = sorted(cancer_dir.glob("*.survival.tsv"))
    if not expr_files or not surv_files:
        raise FileNotFoundError(f"{cancer}: expected *.star_fpkm.tsv and *.survival.tsv")
    expr_path = expr_files[0]
    surv_path = surv_files[0]

    surv = read_survival(surv_path)
    header = expression_header(expr_path)
    sample_cols = [c for c in header[1:] if is_primary_tumor(c)]
    patient_to_sample: Dict[str, str] = {}
    for sample in sorted(sample_cols):
        patient = tcga_patient_id(sample)
        if patient in set(surv["patient"]) and patient not in patient_to_sample:
            patient_to_sample[patient] = sample
    common_patients = sorted(patient_to_sample)
    if len(common_patients) < 50:
        raise ValueError(f"{cancer}: too few matched primary-tumor patients: {len(common_patients)}")

    meta = surv[surv["patient"].isin(common_patients)].copy()
    meta["sample"] = meta["patient"].map(patient_to_sample)
    meta = meta.sort_values("patient").reset_index(drop=True)
    split = train_val_test_split(meta, seed=seed, train_frac=train_frac, val_frac=val_frac)
    train_patients = set(split["train"])
    train_cols = meta.loc[meta["patient"].isin(train_patients), "sample"].tolist()
    selected_samples = meta["sample"].tolist()
    usecols = ["Ensembl_ID"] + selected_samples
    train_positions = [selected_samples.index(s) for s in train_cols]

    pool_accum: Optional[pd.DataFrame] = None
    for chunk in pd.read_csv(expr_path, sep="\t", usecols=usecols, chunksize=chunksize):
        genes = chunk["Ensembl_ID"].astype(str)
        values = chunk[selected_samples].apply(pd.to_numeric, errors="coerce")
        arr = values.to_numpy(dtype=float)
        if arr.shape[0] == 0:
            continue
        var = np.nanvar(arr[:, train_positions], axis=1)
        chunk2 = pd.DataFrame(arr, columns=selected_samples)
        chunk2.insert(0, "gene_id", genes.values)
        chunk2["_train_var"] = var
        keep = min(len(chunk2), max(candidate_pool, gene_count))
        chunk_top = chunk2.nlargest(keep, "_train_var")
        if pool_accum is None:
            pool_accum = chunk_top
        else:
            pool_accum = pd.concat([pool_accum, chunk_top], ignore_index=True)
            # Keep memory bounded for large cohorts such as BRCA.
            if len(pool_accum) > max(candidate_pool * 3, gene_count * 3):
                pool_accum = pool_accum.nlargest(max(candidate_pool, gene_count), "_train_var")
    if pool_accum is None or pool_accum.empty:
        raise ValueError(f"{cancer}: no expression rows read")
    pool = pool_accum
    pool["gene_stem"] = pool["gene_id"].astype(str).str.replace(r"\..*$", "", regex=True)
    pool = pool.sort_values("_train_var", ascending=False).drop_duplicates("gene_stem", keep="first")
    pool = pool.nlargest(max(candidate_pool, gene_count), "_train_var")

    matrix = pool[selected_samples].to_numpy(dtype=float)
    col_median = np.nanmedian(matrix, axis=0)
    inds = np.where(~np.isfinite(matrix))
    if inds[0].size:
        matrix[inds] = np.take(col_median, inds[1])
    matrix = matrix.T

    train_idx = np.array([p in train_patients for p in meta["patient"]])
    X_train = matrix[train_idx]
    X_all_std, _, mu, sd = standardize_train_apply(X_train, matrix)
    # standardize_train_apply returns train-standardized first; rebuild all directly.
    X_all_std = (matrix - mu) / sd

    time_all = meta["time"].to_numpy(dtype=float)
    event_all = meta["event"].to_numpy(dtype=int)
    scores, coefs, method_used = univariate_survival_scores(
        X_all_std[train_idx], time_all[train_idx], event_all[train_idx], cox_method
    )
    cohort_dir = out_dir / cancer
    ensure_dir(cohort_dir)
    meta.to_csv(cohort_dir / "matched_patients.csv", index=False)
    (cohort_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    def build_selected_cohort(final: np.ndarray, label: str) -> CohortData:
        gene_ids = pool.iloc[final]["gene_id"].astype(str).tolist()
        gene_symbols = [
            gene_symbol_map.get(gene_id.split(".")[0], gene_id.split(".")[0])
            for gene_id in gene_ids
        ]
        X = X_all_std[:, final]
        final_scores = scores[final]
        final_coefs = coefs[final]
        pd.DataFrame({
            "gene_id": gene_ids,
            "gene_symbol": gene_symbols,
            "cox_score_train": final_scores,
            "cox_coef_train": final_coefs,
            "rank": np.arange(1, len(gene_ids) + 1),
            "selection": label,
        }).to_csv(cohort_dir / f"selected_genes_{label}.csv", index=False)
        np.save(cohort_dir / f"X_selected_{label}.npy", X)
        if label == "cox":
            pd.DataFrame({
                "gene_id": gene_ids,
                "gene_symbol": gene_symbols,
                "cox_score_train": final_scores,
                "cox_coef_train": final_coefs,
                "rank": np.arange(1, len(gene_ids) + 1),
            }).to_csv(cohort_dir / "selected_genes.csv", index=False)
            np.save(cohort_dir / "X_selected.npy", X)
        return CohortData(
            cancer=cancer,
            gene_ids=gene_ids,
            gene_symbols=gene_symbols,
            sample_ids=selected_samples,
            patients=meta["patient"].tolist(),
            X=X,
            time=time_all,
            event=event_all,
            split=split,
            candidate_pool_size=len(pool),
            cox_method_used=method_used,
            cox_scores=final_scores,
            cox_coefs=final_coefs,
        )

    cox_order = np.argsort(scores)[::-1]
    cox_final = cox_order[: min(gene_count, len(cox_order))]
    variance_final = np.arange(min(gene_count, len(pool)))
    return build_selected_cohort(cox_final, "cox"), build_selected_cohort(variance_final, "variance")


def corr_score_network(X_train: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(X_train.T)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    return normalize01(corr)


def prepare_real_graph_dir(repo_root: Path, work_dir: Path, cohort: CohortData, train_idx: np.ndarray) -> Path:
    g_path = work_dir / cohort.cancer / "graph"
    ensure_dir(g_path)
    X_train_only = cohort.X[np.asarray(train_idx, dtype=bool)]
    np.save(g_path / "X.npy", X_train_only)
    d = np.zeros((cohort.X.shape[1], cohort.X.shape[1]), dtype=int)
    np.savetxt(g_path / "D.txt", d, fmt="%i")
    np.savetxt(g_path / "B.txt", d, fmt="%i")
    (g_path / "gene_ids.json").write_text(json.dumps(cohort.gene_ids, indent=2), encoding="utf-8")
    (g_path / "real_data_split_note.txt").write_text(
        "X.npy contains training patients only; validation and test expression are not used for network scoring.\n",
        encoding="utf-8",
    )
    return g_path


def ml4s_score_network(repo_root: Path, g_path: Path, order: int, timeout_note: List[str]) -> np.ndarray:
    add_repo_to_path(repo_root)
    from learn.gen_feature import Dataset
    import dill
    import xgboost as xgb

    model_root = repo_root / "frozen_spot_baseline" / "model"
    if not (model_root / "1_ml4s.model").exists():
        model_root = repo_root / "model"
    os.environ.setdefault("SURVIVAL_SPOT_MODEL_ROOT", str(model_root))

    dataset = Dataset(str(g_path), is_sachs=True)
    dataset.prepare_zero_order()
    dataset.ml4s_gen_order_feature(1)

    def predict_order(order_id: int, threshold: float = 0.5) -> None:
        feature = np.load(Path(dataset.order_path) / f"{order_id}_order_feature.npy")
        feat_x = feature[:, 3:]
        pair = feature[:, 1:3].astype(int)
        clf = xgb.XGBClassifier(use_label_encoder=False)
        clf.load_model(str(model_root / f"{order_id}_ml4s.model"))
        pred = clf.predict_proba(feat_x)[:, 1]
        curr_skl = {i: set() for i in range(dataset.X.shape[1])}
        curr_pred = {}
        for (i, j), score in zip(pair, pred):
            if float(score) >= threshold:
                curr_skl[int(i)].add(int(j))
                curr_skl[int(j)].add(int(i))
                curr_pred[(int(i), int(j))] = float(score)
        with open(Path(dataset.order_path) / f"{order_id}_order_skl.pkl", "wb") as f:
            dill.dump(curr_skl, f)
        with open(Path(dataset.order_path) / f"{order_id}_order_pred.pkl", "wb") as f:
            dill.dump(curr_pred, f)

    predict_order(1)
    if order >= 2:
        dataset.ml4s_gen_order_feature(2)
        feature = np.load(Path(dataset.order_path) / "2_order_feature.npy")
        feat_x = feature[:, 3:]
        pair = feature[:, 1:3].astype(int)
        clf = xgb.XGBClassifier(use_label_encoder=False)
        clf.load_model(str(model_root / "2_ml4s.model"))
        scores = clf.predict_proba(feat_x)[:, 1]
    else:
        feature = np.load(Path(dataset.order_path) / "1_order_feature.npy")
        feat_x = feature[:, 3:]
        pair = feature[:, 1:3].astype(int)
        clf = xgb.XGBClassifier(use_label_encoder=False)
        clf.load_model(str(model_root / "1_ml4s.model"))
        scores = clf.predict_proba(feat_x)[:, 1]
    S = np.zeros((dataset.X.shape[1], dataset.X.shape[1]), dtype=float)
    for (i, j), score in zip(pair, scores):
        S[int(i), int(j)] = float(score)
        S[int(j), int(i)] = float(score)
    timeout_note.append(f"ml4s_order={order}")
    return normalize01(S)


def base_score_network(repo_root: Path, graph_work_dir: Path, cohort: CohortData, train_idx: np.ndarray, engine: str, order: int) -> Tuple[np.ndarray, str, str]:
    engine = engine.lower()
    note: List[str] = []
    if engine in {"ml4s", "auto"}:
        try:
            g_path = prepare_real_graph_dir(repo_root, graph_work_dir, cohort, train_idx)
            S = ml4s_score_network(repo_root, g_path, order=order, timeout_note=note)
            return S, "ml4s", "; ".join(note)
        except Exception as exc:
            if engine == "ml4s":
                raise
            note.append(f"ml4s_failed={type(exc).__name__}: {exc}")
    S = corr_score_network(cohort.X[train_idx])
    note.append("fallback_corr_train_only")
    return S, "corr", "; ".join(note)


def quantile_calibrate(S_prior: np.ndarray, S_base: np.ndarray) -> np.ndarray:
    prior = np.asarray(S_prior, dtype=float)
    base = np.asarray(S_base, dtype=float)
    upper = np.triu_indices_from(base, k=1)
    source = np.nan_to_num(prior[upper], nan=0.0, posinf=0.0, neginf=0.0)
    target = np.sort(np.nan_to_num(base[upper], nan=0.0, posinf=0.0, neginf=0.0))
    if len(source) == 0:
        return np.zeros_like(base)
    if np.ptp(source) <= 1e-12:
        values = np.full_like(source, float(np.mean(target)))
    else:
        order = np.argsort(source, kind="mergesort")
        values = np.empty_like(source)
        values[order] = target
    out = np.zeros_like(base)
    out[upper] = values
    out[(upper[1], upper[0])] = values
    return normalize01(out)


def prior_from_scores(scores: np.ndarray, prior_type: str, seed: int, temperature: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    if prior_type == "raw_cox_prior":
        weights = softmax(scores, temperature)
    elif prior_type == "inverse_prior":
        weights = softmax(-scores, temperature)
    elif prior_type == "random_prior":
        weights = softmax(rng.normal(size=len(scores)), temperature)
    else:
        raise ValueError(f"Unknown prior_type: {prior_type}")
    return normalize01(np.outer(weights, weights))


def top_edges(S: np.ndarray, k: int) -> List[Tuple[int, int, float]]:
    pairs = [(i, j, float(S[i, j])) for i in range(S.shape[0]) for j in range(i + 1, S.shape[1])]
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[: min(k, len(pairs))]


def genes_from_edges(edges: Sequence[Tuple[int, int, float]], max_genes: int) -> List[int]:
    degree: Dict[int, float] = {}
    for i, j, s in edges:
        degree[i] = degree.get(i, 0.0) + s
        degree[j] = degree.get(j, 0.0) + s
    ranked = sorted(degree, key=lambda g: degree[g], reverse=True)
    return ranked[: min(max_genes, len(ranked))]


def risk_score_from_genes(
    X_train: np.ndarray,
    time_train: np.ndarray,
    event_train: np.ndarray,
    X_eval: np.ndarray,
    gene_idx: Sequence[int],
    cox_method: str,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if not gene_idx:
        return np.zeros(X_eval.shape[0]), np.zeros(0), "no_genes"
    gene_idx = list(gene_idx)
    scores, coefs, method = univariate_survival_scores(X_train[:, gene_idx], time_train, event_train, cox_method)
    if np.all(np.abs(coefs) < 1e-12):
        # Fallback orientation from pseudo survival score.
        pseudo = survival_pseudo_score(time_train, event_train)
        coefs = np.array([
            np.corrcoef(X_train[:, j], pseudo)[0, 1] if np.nanstd(X_train[:, j]) > 1e-8 else 0.0
            for j in gene_idx
        ])
        coefs = np.nan_to_num(coefs, nan=0.0)
    norm = float(np.sum(np.abs(coefs)))
    if norm <= 1e-12:
        weights = np.ones(len(gene_idx)) / len(gene_idx)
    else:
        weights = coefs / norm
    risk = X_eval[:, gene_idx] @ weights
    return np.asarray(risk, dtype=float), weights, method


def evaluate_method(
    cohort: CohortData,
    S: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    top_edges_k: int,
    top_genes_k: int,
    risk_cox_method: str,
) -> Dict[str, object]:
    edges = top_edges(S, top_edges_k)
    genes = genes_from_edges(edges, top_genes_k)
    risk_val, weights, risk_method = risk_score_from_genes(
        cohort.X[train_idx], cohort.time[train_idx], cohort.event[train_idx],
        cohort.X[val_idx], genes, risk_cox_method
    )
    risk_test, _, _ = risk_score_from_genes(
        cohort.X[train_idx], cohort.time[train_idx], cohort.event[train_idx],
        cohort.X[test_idx], genes, risk_cox_method
    )
    threshold = float(np.median(risk_val)) if len(risk_val) else 0.0
    group_test = (risk_test >= threshold).astype(int)
    c_val = harrell_c_index(cohort.time[val_idx], cohort.event[val_idx], risk_val)
    c_test = harrell_c_index(cohort.time[test_idx], cohort.event[test_idx], risk_test)
    chisq, p = logrank_test(cohort.time[test_idx], cohort.event[test_idx], group_test)
    hr = incidence_hr(cohort.time[test_idx], cohort.event[test_idx], group_test)
    return {
        "validation_c_index": c_val,
        "test_c_index": c_test,
        "test_logrank_chisq": chisq,
        "test_logrank_p": p,
        "test_hr_high_vs_low": hr,
        "selected_edge_count": len(edges),
        "selected_gene_count": len(genes),
        "risk_method": risk_method,
        "selected_gene_indices": genes,
        "selected_edges": edges,
    }


def evaluate_gene_set_method(
    cohort: CohortData,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    gene_idx: Sequence[int],
    risk_cox_method: str,
) -> Dict[str, object]:
    genes = list(gene_idx)
    risk_val, weights, risk_method = risk_score_from_genes(
        cohort.X[train_idx], cohort.time[train_idx], cohort.event[train_idx],
        cohort.X[val_idx], genes, risk_cox_method
    )
    risk_test, _, _ = risk_score_from_genes(
        cohort.X[train_idx], cohort.time[train_idx], cohort.event[train_idx],
        cohort.X[test_idx], genes, risk_cox_method
    )
    threshold = float(np.median(risk_val)) if len(risk_val) else 0.0
    group_test = (risk_test >= threshold).astype(int)
    c_val = harrell_c_index(cohort.time[val_idx], cohort.event[val_idx], risk_val)
    c_test = harrell_c_index(cohort.time[test_idx], cohort.event[test_idx], risk_test)
    chisq, p = logrank_test(cohort.time[test_idx], cohort.event[test_idx], group_test)
    hr = incidence_hr(cohort.time[test_idx], cohort.event[test_idx], group_test)
    return {
        "validation_c_index": c_val,
        "test_c_index": c_test,
        "test_logrank_chisq": chisq,
        "test_logrank_p": p,
        "test_hr_high_vs_low": hr,
        "selected_edge_count": 0,
        "selected_gene_count": len(genes),
        "risk_method": risk_method,
        "selected_gene_indices": genes,
        "selected_edges": [],
    }


def save_network_files(out_dir: Path, cohort: CohortData, method: str, alpha: float, result: Dict[str, object]) -> None:
    safe_method = method.replace(" ", "_").replace("/", "_")
    base = out_dir / cohort.cancer / safe_method
    ensure_dir(base)
    selected_indices = list(result["selected_gene_indices"])
    genes = [cohort.gene_ids[i] for i in selected_indices]
    degree = {i: 0 for i in selected_indices}
    weighted_degree = {i: 0.0 for i in selected_indices}
    for rank, (i, j, score) in enumerate(result["selected_edges"], start=1):
        degree[i] = degree.get(i, 0) + 1
        degree[j] = degree.get(j, 0) + 1
        weighted_degree[i] = weighted_degree.get(i, 0.0) + float(score)
        weighted_degree[j] = weighted_degree.get(j, 0.0) + float(score)
    node_rows = []
    for rank, idx in enumerate(selected_indices, start=1):
        node_rows.append({
            "rank": rank,
            "node_id": int(idx),
            "gene_id": cohort.gene_ids[idx],
            "gene_symbol": cohort.gene_symbols[idx] if idx < len(cohort.gene_symbols) else cohort.gene_ids[idx].split(".")[0],
            "cox_score_train": float(cohort.cox_scores[idx]) if idx < len(cohort.cox_scores) else np.nan,
            "cox_coef_train": float(cohort.cox_coefs[idx]) if idx < len(cohort.cox_coefs) else np.nan,
            "degree": int(degree.get(idx, 0)),
            "weighted_degree": float(weighted_degree.get(idx, 0.0)),
        })
    pd.DataFrame(node_rows).to_csv(base / "top_network_genes.csv", index=False)
    pd.DataFrame(node_rows).to_csv(base / "network_nodes.csv", index=False)

    edge_rows = []
    for rank, (i, j, score) in enumerate(result["selected_edges"], start=1):
        edge_rows.append({
            "rank": rank,
            "source_id": int(i),
            "target_id": int(j),
            "gene_i": cohort.gene_ids[i],
            "gene_j": cohort.gene_ids[j],
            "symbol_i": cohort.gene_symbols[i] if i < len(cohort.gene_symbols) else cohort.gene_ids[i].split(".")[0],
            "symbol_j": cohort.gene_symbols[j] if j < len(cohort.gene_symbols) else cohort.gene_ids[j].split(".")[0],
            "score": float(score),
            "edge_type": "undirected_support",
        })
    pd.DataFrame(edge_rows).to_csv(base / "top_network_edges.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(base / "network_edges.csv", index=False)
    save_graphml(base / "network.graphml", node_rows, edge_rows)
    save_network_png(base / "network.png", method, cohort.cancer, node_rows, edge_rows)
    meta = {k: v for k, v in result.items() if k not in {"selected_gene_indices", "selected_edges"}}
    meta["alpha"] = alpha
    meta["network_interpretation"] = (
        "Real-data graph is an inferred edge-support network over selected genes. "
        "TCGA has no ground-truth ADMG, so edge directions and bidirected edge types are not validated here."
    )
    (base / "metrics.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def save_graphml(path: Path, node_rows: List[Dict[str, object]], edge_rows: List[Dict[str, object]]) -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="gene_id" for="node" attr.name="gene_id" attr.type="string"/>',
        '  <key id="gene_symbol" for="node" attr.name="gene_symbol" attr.type="string"/>',
        '  <key id="cox_score_train" for="node" attr.name="cox_score_train" attr.type="double"/>',
        '  <key id="cox_coef_train" for="node" attr.name="cox_coef_train" attr.type="double"/>',
        '  <key id="degree" for="node" attr.name="degree" attr.type="int"/>',
        '  <key id="weighted_degree" for="node" attr.name="weighted_degree" attr.type="double"/>',
        '  <key id="score" for="edge" attr.name="score" attr.type="double"/>',
        '  <key id="edge_type" for="edge" attr.name="edge_type" attr.type="string"/>',
        '  <graph edgedefault="undirected">',
    ]
    node_ids = {int(row["node_id"]) for row in node_rows}
    for row in node_rows:
        node_id = int(row["node_id"])
        lines.append(f'    <node id="n{node_id}">')
        for key in ["gene_id", "gene_symbol", "cox_score_train", "cox_coef_train", "degree", "weighted_degree"]:
            lines.append(f'      <data key="{key}">{escape(str(row.get(key, "")))}</data>')
        lines.append("    </node>")
    for row in edge_rows:
        source = int(row["source_id"])
        target = int(row["target_id"])
        if source not in node_ids or target not in node_ids:
            continue
        lines.append(
            f'    <edge id="e{int(row["rank"])}" source="n{source}" target="n{target}">'
        )
        lines.append(f'      <data key="score">{float(row["score"]):.8g}</data>')
        lines.append(f'      <data key="edge_type">{escape(str(row.get("edge_type", "")))}</data>')
        lines.append("    </edge>")
    lines.extend(["  </graph>", "</graphml>"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_network_png(
    path: Path,
    method: str,
    cancer: str,
    node_rows: List[Dict[str, object]],
    edge_rows: List[Dict[str, object]],
) -> None:
    if not edge_rows or not node_rows:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    ranked_nodes = sorted(
        node_rows,
        key=lambda row: (float(row.get("weighted_degree", 0.0)), int(row.get("degree", 0))),
        reverse=True,
    )
    node_ids = [int(row["node_id"]) for row in ranked_nodes]
    n = len(node_ids)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {node_id: (float(np.cos(a)), float(np.sin(a))) for node_id, a in zip(node_ids, angles)}
    weight_lookup = {int(row["node_id"]): float(row.get("weighted_degree", 0.0)) for row in node_rows}
    max_weight = max(weight_lookup.values()) if weight_lookup else 1.0
    max_weight = max(max_weight, 1e-12)

    fig, ax = plt.subplots(figsize=(8.0, 8.0), dpi=220)
    ax.set_aspect("equal")
    ax.axis("off")
    for row in edge_rows:
        source = int(row["source_id"])
        target = int(row["target_id"])
        if source not in pos or target not in pos:
            continue
        x1, y1 = pos[source]
        x2, y2 = pos[target]
        score = float(row.get("score", 0.0))
        ax.plot([x1, x2], [y1, y2], color="#8a8f98", linewidth=0.25 + 1.6 * score, alpha=0.28)

    xs = [pos[node_id][0] for node_id in node_ids]
    ys = [pos[node_id][1] for node_id in node_ids]
    sizes = [18.0 + 180.0 * weight_lookup.get(node_id, 0.0) / max_weight for node_id in node_ids]
    ax.scatter(xs, ys, s=sizes, color="#1f77b4", edgecolor="white", linewidth=0.35, zorder=3)

    label_rows = ranked_nodes[: min(25, len(ranked_nodes))]
    for row in label_rows:
        node_id = int(row["node_id"])
        x, y = pos[node_id]
        label = str(row.get("gene_symbol") or row["gene_id"]).split(".")[0]
        ax.text(x * 1.08, y * 1.08, label, fontsize=5.5, ha="center", va="center", color="#1f2933")
    ax.set_title(f"{cancer} {method} inferred network", fontsize=10, pad=10)
    fig.tight_layout(pad=0.5)
    fig.savefig(path)
    plt.close(fig)


def process_cohort(args: argparse.Namespace, cancer_dir: Path, out_root: Path) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    start = time.time()
    cancer = cancer_dir.name
    cohort_seed = stable_seed(args.seed, cancer)
    gene_symbol_map = load_gene_symbol_map(args.gene_symbol_map)
    cohort, variance_cohort = prepare_cohort(
        cancer_dir=cancer_dir,
        out_dir=out_root / "prepared",
        gene_count=args.gene_count,
        candidate_pool=args.candidate_pool,
        seed=cohort_seed,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        chunksize=args.chunksize,
        cox_method=args.cox_method,
        gene_symbol_map=gene_symbol_map,
    )
    if args.require_lifelines_cox and uses_fallback(cohort.cox_method_used):
        raise RuntimeError(
            f"{cancer}: Cox prior fell back instead of using lifelines Cox: {cohort.cox_method_used}"
        )
    patients = np.asarray(cohort.patients)
    train_idx = np.isin(patients, cohort.split["train"])
    val_idx = np.isin(patients, cohort.split["val"])
    test_idx = np.isin(patients, cohort.split["test"])

    S_base, engine_used, engine_note = base_score_network(
        Path(args.repo_root),
        out_root / "spot_work_cox",
        cohort,
        train_idx=train_idx,
        engine=args.spot_engine,
        order=args.spot_order,
    )
    np.save(out_root / "prepared" / cancer / "S_base.npy", S_base)

    S_variance, variance_engine_used, variance_engine_note = base_score_network(
        Path(args.repo_root),
        out_root / "spot_work_variance",
        variance_cohort,
        train_idx=train_idx,
        engine=args.spot_engine,
        order=args.spot_order,
    )
    np.save(out_root / "prepared" / cancer / "S_variance.npy", S_variance)
    S_corr = corr_score_network(cohort.X[train_idx])
    np.save(out_root / "prepared" / cancer / "S_corr.npy", S_corr)

    priors = {
        "raw_cox_prior": prior_from_scores(cohort.cox_scores, "raw_cox_prior", stable_seed(cohort_seed, "raw"), args.prior_temperature),
        "inverse_prior": prior_from_scores(cohort.cox_scores, "inverse_prior", stable_seed(cohort_seed, "inverse"), args.prior_temperature),
    }
    for name, mat in priors.items():
        np.save(out_root / "prepared" / cancer / f"{name}.npy", mat)

    rows: List[Dict[str, object]] = []
    method_results: Dict[Tuple[str, float], Dict[str, object]] = {}

    def fused_prior(prior_matrix: np.ndarray, alpha: float) -> np.ndarray:
        if alpha == 0.0:
            return S_base
        calibrated = quantile_calibrate(prior_matrix, S_base)
        return normalize01((1.0 - alpha) * S_base + alpha * calibrated)

    def select_alpha_for_prior(prior_matrix: np.ndarray, method_label: str) -> Tuple[float, Dict[str, object]]:
        best_alpha_local: Optional[float] = None
        best_val_local = -np.inf
        best_result_local: Optional[Dict[str, object]] = None
        for alpha in args.alphas:
            S = fused_prior(prior_matrix, alpha)
            result = evaluate_method(
                cohort, S, train_idx, val_idx, test_idx,
                top_edges_k=args.top_edges, top_genes_k=args.top_genes,
                risk_cox_method=args.risk_cox_method,
            )
            method_results[(method_label, float(alpha))] = result
            val = result["validation_c_index"]
            if np.isfinite(val) and val > best_val_local:
                best_val_local = float(val)
                best_alpha_local = float(alpha)
                best_result_local = result
        if best_alpha_local is None or best_result_local is None:
            return 0.0, evaluate_method(
                cohort, S_base, train_idx, val_idx, test_idx,
                top_edges_k=args.top_edges, top_genes_k=args.top_genes,
                risk_cox_method=args.risk_cox_method,
            )
        return best_alpha_local, best_result_local

    def select_best_random_prior() -> Tuple[float, int, Dict[str, object]]:
        best_seed_idx = 0
        best_alpha_local = 0.0
        best_val_local = -np.inf
        best_result_local: Optional[Dict[str, object]] = None
        repeats = max(1, int(args.random_prior_repeats))
        for seed_idx in range(repeats):
            prior = prior_from_scores(
                cohort.cox_scores,
                "random_prior",
                stable_seed(cohort_seed, "random", seed_idx),
                args.prior_temperature,
            )
            np.save(out_root / "prepared" / cancer / f"random_prior_seed{seed_idx}.npy", prior)
            alpha, result = select_alpha_for_prior(prior, f"random prior seed {seed_idx}")
            val = result["validation_c_index"]
            if np.isfinite(val) and val > best_val_local:
                best_val_local = float(val)
                best_seed_idx = seed_idx
                best_alpha_local = float(alpha)
                best_result_local = result
        if best_result_local is None:
            best_result_local = method_results.get(("Cox-filtered SPOT", 0.0))
            if best_result_local is None:
                best_result_local = evaluate_method(
                    cohort, S_base, train_idx, val_idx, test_idx,
                    top_edges_k=args.top_edges, top_genes_k=args.top_genes,
                    risk_cox_method=args.risk_cox_method,
                )
        return best_alpha_local, best_seed_idx, best_result_local

    # Non-graph Cox baseline on the same Cox-selected genes.
    cox_only_result = evaluate_gene_set_method(
        cohort, train_idx, val_idx, test_idx,
        gene_idx=list(range(min(args.top_genes, len(cohort.gene_ids)))),
        risk_cox_method=args.risk_cox_method,
    )
    save_network_files(out_root / "networks", cohort, "Cox-only risk score", 0.0, cox_only_result)

    # Same SPOT engine after variance-only gene filtering; no survival information enters selection.
    variance_result = evaluate_method(
        variance_cohort, S_variance, train_idx, val_idx, test_idx,
        top_edges_k=args.top_edges, top_genes_k=args.top_genes,
        risk_cox_method=args.risk_cox_method,
    )
    save_network_files(out_root / "networks", variance_cohort, "Variance-filtered SPOT", 0.0, variance_result)

    # Simple train-only correlation network on the same Cox-selected genes.
    corr_result = evaluate_method(
        cohort, S_corr, train_idx, val_idx, test_idx,
        top_edges_k=args.top_edges, top_genes_k=args.top_genes,
        risk_cox_method=args.risk_cox_method,
    )
    save_network_files(out_root / "networks", cohort, "Correlation network", 0.0, corr_result)

    # Cox-filtered SPOT baseline.
    base_result = evaluate_method(
        cohort, S_base, train_idx, val_idx, test_idx,
        top_edges_k=args.top_edges, top_genes_k=args.top_genes,
        risk_cox_method=args.risk_cox_method,
    )
    method_results[("Cox-filtered SPOT", 0.0)] = base_result
    save_network_files(out_root / "networks", cohort, "Cox-filtered SPOT", 0.0, base_result)

    # Select alpha only on validation for each prior family.
    best_alpha, selected_survival = select_alpha_for_prior(priors["raw_cox_prior"], "Survival-SPOT")
    save_network_files(out_root / "networks", cohort, "Survival-SPOT", best_alpha, selected_survival)

    inverse_alpha, inverse_result = select_alpha_for_prior(priors["inverse_prior"], "inverse prior")
    save_network_files(out_root / "networks", cohort, "inverse prior", inverse_alpha, inverse_result)
    random_alpha, random_seed_idx, random_result = select_best_random_prior()
    save_network_files(out_root / "networks", cohort, "random prior", random_alpha, random_result)

    common = {
        "cancer": cancer,
        "n_patients": len(cohort.patients),
        "n_events": int(np.sum(cohort.event)),
        "n_train": int(np.sum(train_idx)),
        "n_val": int(np.sum(val_idx)),
        "n_test": int(np.sum(test_idx)),
        "gene_count": len(cohort.gene_ids),
        "candidate_pool_size": cohort.candidate_pool_size,
        "spot_engine_used": engine_used,
        "spot_engine_note": engine_note,
        "variance_spot_engine_used": variance_engine_used,
        "variance_spot_engine_note": variance_engine_note,
        "cox_prior_method": cohort.cox_method_used,
        "survival_selected_alpha_by_validation": best_alpha,
        "inverse_selected_alpha_by_validation": inverse_alpha,
        "random_selected_alpha_by_validation": random_alpha,
        "random_prior_selected_seed": random_seed_idx,
        "random_prior_repeats": max(1, int(args.random_prior_repeats)),
        "top_edges": args.top_edges,
        "top_genes": args.top_genes,
        "runtime_sec": time.time() - start,
    }

    def add_row(
        method: str,
        alpha: float,
        prior_type: str,
        result: Dict[str, object],
        gene_filter: str,
        spot_engine_override: Optional[str] = None,
        spot_engine_note_override: Optional[str] = None,
    ) -> None:
        row = dict(common)
        row.update({
            "method": method,
            "prior_type": prior_type,
            "gene_filter": gene_filter,
            "alpha": alpha,
            "selected_alpha_by_validation": alpha,
            "validation_c_index": result["validation_c_index"],
            "test_c_index": result["test_c_index"],
            "test_hr_high_vs_low": result["test_hr_high_vs_low"],
            "test_logrank_p": result["test_logrank_p"],
            "test_logrank_chisq": result["test_logrank_chisq"],
            "selected_edge_count": result["selected_edge_count"],
            "selected_gene_count": result["selected_gene_count"],
            "risk_method": result["risk_method"],
        })
        if spot_engine_override is not None:
            row["spot_engine_used"] = spot_engine_override
        if spot_engine_note_override is not None:
            row["spot_engine_note"] = spot_engine_note_override
        rows.append(row)

    add_row("Cox-only risk score", 0.0, "none", cox_only_result, "cox_selected", "none", "no_graph")
    add_row(
        "Variance-filtered SPOT", 0.0, "none", variance_result, "variance_selected",
        variance_engine_used, variance_engine_note
    )
    add_row("Cox-filtered SPOT", 0.0, "none", base_result, "cox_selected")
    add_row("Correlation network", 0.0, "train_correlation", corr_result, "cox_selected", "corr", "explicit_corr_train_only")
    add_row("Survival-SPOT", best_alpha, "raw_cox_prior", selected_survival, "cox_selected")
    add_row("random prior", random_alpha, "random_prior_validation_selected", random_result, "cox_selected")
    add_row("inverse prior", inverse_alpha, "inverse_prior", inverse_result, "cox_selected")

    if args.require_lifelines_cox:
        fallback_rows = [
            f"{row['method']} risk_method={row['risk_method']}"
            for row in rows
            if uses_fallback(row.get("risk_method"))
        ]
        if fallback_rows:
            raise RuntimeError(
                f"{cancer}: risk scoring fell back instead of using lifelines Cox: "
                + " | ".join(fallback_rows)
            )

    cohort_summary = {
        **common,
        "status": "ok",
    }
    return rows, cohort_summary


def append_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    exists = path.exists() and path.stat().st_size > 0
    columns = list(rows[0].keys())
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary_tables(out_root: Path) -> None:
    raw_path = out_root / "raw" / "tcga_real_validation_raw.csv"
    if not raw_path.exists():
        return
    df = pd.read_csv(raw_path)
    df.to_csv(out_root / "tables" / "R2_heldout_survival_performance.csv", index=False)
    cohort_cols = [
        "cancer", "n_patients", "n_events", "n_train", "n_val", "n_test",
        "gene_count", "candidate_pool_size", "spot_engine_used", "cox_prior_method",
    ]
    cohorts = df[cohort_cols].drop_duplicates("cancer")
    cohorts.to_csv(out_root / "tables" / "R1_cohort_information.csv", index=False)
    perf = df.pivot_table(
        index=["cancer"],
        columns=["method"],
        values=["test_c_index", "test_hr_high_vs_low", "test_logrank_p"],
        aggfunc="first",
    )
    perf.to_csv(out_root / "tables" / "R2_pivot_for_paper.csv")
    # Placeholder files make absent analyses explicit rather than silently missing.
    pd.DataFrame([{
        "status": "clinical covariates unavailable in downloaded survival TSV; provide age/stage table to run adjusted Cox",
    }]).to_csv(out_root / "tables" / "R3_clinical_adjustment_placeholder.csv", index=False)
    pd.DataFrame([{
        "status": "pathway enrichment requires offline gene-set mapping/list; top network genes were exported per method",
    }]).to_csv(out_root / "tables" / "R4_enrichment_placeholder.csv", index=False)
    pd.DataFrame([{
        "status": "bootstrap stability not run by default; use exported networks or rerun with future stability extension",
    }]).to_csv(out_root / "tables" / "R5_stability_placeholder.csv", index=False)


def discover_cancer_dirs(tcga_root: Path, cohorts: Optional[str]) -> List[Path]:
    dirs = sorted([p for p in tcga_root.iterdir() if p.is_dir()])
    if cohorts:
        wanted = {x.strip().upper() for x in cohorts.split(",") if x.strip()}
        dirs = [p for p in dirs if p.name.upper() in wanted]
    return dirs


def parse_alphas(text: str) -> List[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if 0.0 not in values:
        values = [0.0] + values
    return sorted(set(values))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=str(Path.cwd()))
    parser.add_argument("--tcga-root", default=str(Path.cwd() / "TCGA data"))
    parser.add_argument("--out-root", default=str(Path.cwd() / "TCGA_real_results"))
    parser.add_argument(
        "--gene-symbol-map",
        default=str(Path.cwd() / "results" / "tcga" / "gene_resources" / "hgnc_ensembl_symbol_map.csv"),
    )
    parser.add_argument("--cohorts", default="", help="Comma-separated cancer types, e.g. KIRC,LUAD. Empty means all.")
    parser.add_argument("--gene-count", type=int, default=300)
    parser.add_argument("--candidate-pool", type=int, default=1500)
    parser.add_argument("--top-edges", type=int, default=200)
    parser.add_argument("--top-genes", type=int, default=100)
    parser.add_argument("--alphas", default="0,0.02,0.05,0.1,0.2")
    parser.add_argument("--spot-engine", choices=["auto", "ml4s", "corr"], default="auto")
    parser.add_argument("--spot-order", type=int, choices=[1, 2], default=1)
    parser.add_argument("--cox-method", choices=["auto", "lifelines", "fallback"], default="lifelines")
    parser.add_argument("--risk-cox-method", choices=["auto", "lifelines", "fallback"], default="lifelines")
    parser.add_argument("--random-prior-repeats", type=int, default=5)
    parser.add_argument(
        "--require-lifelines-cox",
        action="store_true",
        help="Fail a cohort if Cox prior or risk scoring falls back to survival-correlation.",
    )
    parser.add_argument("--prior-temperature", type=float, default=1.0)
    parser.add_argument("--train-frac", type=float, default=0.60)
    parser.add_argument("--val-frac", type=float, default=0.20)
    parser.add_argument("--chunksize", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.alphas = parse_alphas(args.alphas)

    repo_root = Path(args.repo_root)
    tcga_root = Path(args.tcga_root)
    out_root = Path(args.out_root)
    for sub in ["raw", "tables", "logs", "prepared", "networks", "spot_work"]:
        ensure_dir(out_root / sub)

    cancer_dirs = discover_cancer_dirs(tcga_root, args.cohorts)
    if not cancer_dirs:
        raise SystemExit(f"No cohorts found under {tcga_root}")

    manifest = {
        "repo_root": str(repo_root),
        "tcga_root": str(tcga_root),
        "out_root": str(out_root),
        "cohorts": [p.name for p in cancer_dirs],
        "args": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()},
        "no_leakage_design": {
            "gene_filtering": "training split only",
            "cox_prior": "training split only",
            "alpha_selection": "validation split only",
            "final_metrics": "test split only",
        },
    }
    (out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    if args.dry_run:
        rows = []
        for cdir in cancer_dirs:
            surv = read_survival(next(cdir.glob("*.survival.tsv")))
            header = expression_header(next(cdir.glob("*.star_fpkm.tsv")))
            tumor_samples = [c for c in header[1:] if is_primary_tumor(c)]
            matched = sorted({tcga_patient_id(s) for s in tumor_samples} & set(surv["patient"]))
            rows.append({
                "cancer": cdir.name,
                "survival_patients": len(surv),
                "primary_tumor_samples": len(tumor_samples),
                "matched_primary_tumor_patients": len(matched),
                "events_matched": int(surv[surv["patient"].isin(matched)]["event"].sum()),
            })
        pd.DataFrame(rows).to_csv(out_root / "tables" / "dry_run_cohort_check.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        return 0

    all_summaries = []
    for cdir in cancer_dirs:
        log_path = out_root / "logs" / f"{cdir.name}.log"
        print(f"START {cdir.name} log={log_path}", flush=True)
        try:
            rows, summary = process_cohort(args, cdir, out_root)
            append_csv(out_root / "raw" / "tcga_real_validation_raw.csv", rows)
            all_summaries.append(summary)
            log_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            print(
                f"END {cdir.name} status=ok survival_alpha={summary['survival_selected_alpha_by_validation']} "
                f"inverse_alpha={summary['inverse_selected_alpha_by_validation']} "
                f"random_alpha={summary['random_selected_alpha_by_validation']} "
                f"engine={summary['spot_engine_used']}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "cancer": cdir.name,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            all_summaries.append(failure)
            log_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
            append_csv(out_root / "raw" / "tcga_real_validation_failures.csv", [failure])
            print(f"END {cdir.name} status=failed error={type(exc).__name__}: {exc}", flush=True)
            continue

    pd.DataFrame(all_summaries).to_csv(out_root / "raw" / "tcga_real_validation_summary.csv", index=False)
    write_summary_tables(out_root)
    print(f"DONE out_root={out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
