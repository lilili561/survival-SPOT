from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from lifelines.statistics import logrank_test
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored


DEFAULT_ROOT = Path("TCGA_real_results")
DEFAULT_OUT = Path("results/tcga/penalized_cox_recomputed")
DEFAULT_COHORTS = "BRCA,COAD,HNSC,KIRC,LIHC,LUAD,LUSC,STAD"


def load_split(path: Path) -> dict[str, set[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: set(v) for k, v in data.items()}


def make_y(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    return np.array(list(zip(event.astype(bool), time.astype(float))), dtype=[("event", "?"), ("time", "<f8")])


def cindex(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    try:
        return float(concordance_index_censored(event.astype(bool), time.astype(float), np.asarray(risk, dtype=float))[0])
    except Exception:
        return float("nan")


def incidence_hr(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> float:
    group = np.asarray(group).astype(bool)
    if group.sum() == 0 or (~group).sum() == 0:
        return float("nan")
    high_events = float(event[group].sum())
    low_events = float(event[~group].sum())
    high_time = float(np.maximum(time[group].sum(), 1e-12))
    low_time = float(np.maximum(time[~group].sum(), 1e-12))
    if low_events <= 0 or high_events <= 0:
        return float("nan")
    return (high_events / high_time) / (low_events / low_time)


def logrank_p(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    group = np.asarray(group).astype(bool)
    if group.sum() == 0 or (~group).sum() == 0:
        return float("nan"), float("nan")
    result = logrank_test(
        time[group],
        time[~group],
        event_observed_A=event[group],
        event_observed_B=event[~group],
    )
    return float(result.test_statistic), float(result.p_value)


def load_cohort(root: Path, cohort: str) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    prepared = root / "prepared" / cohort
    X = np.load(prepared / "X_selected.npy")
    patients = pd.read_csv(prepared / "matched_patients.csv")
    split = load_split(prepared / "split.json")
    patient_ids = patients["patient"].astype(str).to_numpy()
    idx = {
        name: np.asarray([p in ids for p in patient_ids], dtype=bool)
        for name, ids in split.items()
    }
    return X, patients, patients["time"].to_numpy(float), patients["event"].to_numpy(int), idx


def fit_penalized_path(X_train: np.ndarray, y_train: np.ndarray, l1_ratio: float, n_alphas: int) -> CoxnetSurvivalAnalysis:
    model = CoxnetSurvivalAnalysis(
        l1_ratio=l1_ratio,
        n_alphas=n_alphas,
        alpha_min_ratio=0.01,
        max_iter=100000,
        tol=1e-7,
        fit_baseline_model=False,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: CoxnetSurvivalAnalysis,
    X: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    method: str,
    cohort: str,
) -> dict[str, object]:
    val_scores = []
    for alpha in model.alphas_:
        risk_val = model.predict(X[val_idx], alpha=float(alpha))
        val_scores.append(cindex(time[val_idx], event[val_idx], risk_val))
    val_scores_arr = np.asarray(val_scores, dtype=float)
    best_i = int(np.nanargmax(val_scores_arr)) if np.isfinite(val_scores_arr).any() else 0
    best_alpha = float(model.alphas_[best_i])
    risk_train = model.predict(X[train_idx], alpha=best_alpha)
    risk_val = model.predict(X[val_idx], alpha=best_alpha)
    risk_test = model.predict(X[test_idx], alpha=best_alpha)
    threshold = float(np.nanmedian(risk_val)) if len(risk_val) else 0.0
    group_test = risk_test >= threshold
    chisq, p = logrank_p(time[test_idx], event[test_idx], group_test)
    coef = model.coef_[:, best_i]
    return {
        "cancer": cohort,
        "method": method,
        "selected_alpha_regularization": best_alpha,
        "l1_ratio": float(model.l1_ratio),
        "n_train": int(train_idx.sum()),
        "n_val": int(val_idx.sum()),
        "n_test": int(test_idx.sum()),
        "n_events_train": int(event[train_idx].sum()),
        "n_events_test": int(event[test_idx].sum()),
        "n_features": int(X.shape[1]),
        "nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-10)),
        "train_c_index": cindex(time[train_idx], event[train_idx], risk_train),
        "validation_c_index": cindex(time[val_idx], event[val_idx], risk_val),
        "test_c_index": cindex(time[test_idx], event[test_idx], risk_test),
        "test_hr_high_vs_low": incidence_hr(time[test_idx], event[test_idx], group_test),
        "test_logrank_chisq": chisq,
        "test_logrank_p": p,
    }


def mean_sd(series: pd.Series) -> str:
    vals = pd.to_numeric(series, errors="coerce").dropna()
    if vals.empty:
        return ""
    return f"{vals.mean():.4f} +/- {vals.std(ddof=1):.4f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cohorts", default=DEFAULT_COHORTS)
    parser.add_argument("--n-alphas", type=int, default=60)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = [("Cox-Lasso", 1.0), ("Elastic Net Cox", 0.5)]
    for cohort in [x.strip() for x in args.cohorts.split(",") if x.strip()]:
        X, patients, time, event, idx = load_cohort(args.root, cohort)
        y_train = make_y(time[idx["train"]], event[idx["train"]])
        for method, l1_ratio in methods:
            try:
                model = fit_penalized_path(X[idx["train"]], y_train, l1_ratio=l1_ratio, n_alphas=args.n_alphas)
                rec = evaluate_model(model, X, time, event, idx["train"], idx["val"], idx["test"], method, cohort)
                rec["status"] = "ok"
                rec["error"] = ""
            except Exception as exc:
                rec = {
                    "cancer": cohort,
                    "method": method,
                    "status": "failed",
                    "error": repr(exc),
                }
            rows.append(rec)
            pd.DataFrame(rows).to_csv(args.out / "tcga_penalized_cox_baselines_raw.csv", index=False, encoding="utf-8-sig")

    raw = pd.DataFrame(rows)
    ok = raw[raw["status"] == "ok"].copy()
    summary_rows = []
    if not ok.empty:
        for method, group in ok.groupby("method", sort=False):
            summary_rows.append({
                "method": method,
                "cohorts": int(group["cancer"].nunique()),
                "test_c_index": mean_sd(group["test_c_index"]),
                "test_hr_high_vs_low": mean_sd(group["test_hr_high_vs_low"]),
                "test_logrank_p": mean_sd(group["test_logrank_p"]),
                "nonzero_coefficients": mean_sd(group["nonzero_coefficients"]),
            })
    pd.DataFrame(summary_rows).to_csv(args.out / "tcga_penalized_cox_baselines_summary_mean_sd.csv", index=False, encoding="utf-8-sig")
    print(args.out)
    print(raw.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
