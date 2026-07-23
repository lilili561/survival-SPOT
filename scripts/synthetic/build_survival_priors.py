import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ensure_dir


def softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - np.nanmax(x)
    ex = np.exp(x)
    return ex / np.maximum(ex.sum(), 1e-12)


def normalize01(M):
    M = np.asarray(M, dtype=float)
    out = M.copy()
    finite = out[np.isfinite(out)]
    if finite.size == 0:
        return np.zeros_like(out)
    lo, hi = finite.min(), finite.max()
    if hi > lo:
        out = (out - lo) / (hi - lo)
    else:
        out = np.zeros_like(out)
    np.fill_diagonal(out, 0)
    return out


def stable_name_seed(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def fallback_scores(X, time, event, fallback_reason):
    pseudo = event.astype(float) - np.log1p(time) / np.maximum(np.log1p(time).std(), 1e-12)
    scores, coefs, pvals, zvals, success, errors = [], [], [], [], [], []
    for j in range(X.shape[1]):
        x = X[:, j]
        if x.std() == 0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(x, pseudo)[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        scores.append(abs(corr))
        coefs.append(corr)
        pvals.append(np.nan)
        zvals.append(np.nan)
        success.append(True)
        errors.append("")
    return {
        "scores": np.asarray(scores),
        "coefs": coefs,
        "pvals": pvals,
        "zvals": zvals,
        "success": success,
        "errors": errors,
        "lifelines_available": False,
        "cox_method": "fallback",
        "cox_fallback": True,
        "fallback_reason": fallback_reason,
    }


def cox_scores(X, time, event):
    try:
        from lifelines import CoxPHFitter
    except Exception as exc:
        return fallback_scores(X, time, event, f"lifelines import failed: {type(exc).__name__}: {exc}")

    scores, coefs, pvals, zvals, success, errors = [], [], [], [], [], []
    for j in range(X.shape[1]):
        df = pd.DataFrame({"time": time, "event": event.astype(int), "x": X[:, j]})
        try:
            cph = CoxPHFitter()
            cph.fit(df, duration_col="time", event_col="event", show_progress=False)
            row = cph.summary.loc["x"]
            z = float(row.get("z", np.nan))
            p = float(row.get("p", np.nan))
            coef = float(row.get("coef", np.nan))
            score = abs(z) if np.isfinite(z) else (-np.log10(p + 1e-10) if np.isfinite(p) else 0.0)
            scores.append(float(score))
            coefs.append(coef)
            pvals.append(p)
            zvals.append(z)
            success.append(True)
            errors.append("")
        except Exception as exc:
            scores.append(0.0)
            coefs.append(np.nan)
            pvals.append(np.nan)
            zvals.append(np.nan)
            success.append(False)
            errors.append(f"{type(exc).__name__}: {exc}")

    success_count = int(np.sum(success))
    if success_count > 0:
        return {
            "scores": np.asarray(scores),
            "coefs": coefs,
            "pvals": pvals,
            "zvals": zvals,
            "success": success,
            "errors": errors,
            "lifelines_available": True,
            "cox_method": "lifelines_coxph",
            "cox_fallback": False,
            "fallback_reason": "",
        }

    first_errors = "; ".join([e for e in errors if e][:3])
    reason = "all lifelines gene-level Cox fits failed"
    if first_errors:
        reason += f"; first errors: {first_errors}"
    fallback = fallback_scores(X, time, event, reason)
    fallback["lifelines_available"] = True
    return fallback


def save_prior(base, prior_type, weights, cox, temperature, seed):
    ensure_dir(base)
    scores = cox["scores"]
    coefs = cox["coefs"]
    pvals = cox["pvals"]
    zvals = cox["zvals"]
    success = cox["success"]
    S = normalize01(np.outer(weights, weights))
    np.save(base / "survival_weights.npy", weights)
    np.save(base / "survival_prior.npy", S)
    pd.DataFrame({
        "gene": np.arange(len(weights)),
        "score": scores,
        "weight": weights,
        "coefficient": coefs,
        "p_value": pvals,
        "z": zvals,
        "cox_success": success,
        "cox_method": cox["cox_method"],
        "error": cox["errors"],
    }).to_csv(base / "cox_scores.csv", index=False)
    meta = {
        "prior_type": prior_type,
        "temperature": temperature,
        "lifelines_available": bool(cox["lifelines_available"]),
        "cox_method": cox["cox_method"],
        "cox_fallback": bool(cox["cox_fallback"]),
        "cox_success_count": int(np.sum(success)),
        "cox_failure_count": int(len(success) - np.sum(success)),
        "fallback_reason": cox["fallback_reason"],
        "seed": seed,
        "no_leakage": "Constructed without reading D.txt, B.txt, cpag.pkl, hidden_module, or selected_genes.npy.",
    }
    (base / "survival_prior_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return S, meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--survival-dir", default="synthetic_results/survival_data")
    p.add_argument("--out-dir", default="synthetic_results/priors")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    p.add_argument("--regimes", nargs="+", default=["module_aligned", "random_gene", "null", "shuffled", "misleading", "weak_signal", "dispersed_gene"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=1e-10)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    frozen = Path(args.frozen_root)
    surv = Path(args.survival_dir)
    out_root = Path(args.out_dir)
    rows = []
    for idx in range(args.graph_count):
        gid = f"{args.node_class}_{idx}"
        X = np.load(frozen / "data" / "test" / gid / "X.npy")
        for regime in args.regimes:
            sdir = surv / regime / gid
            time = np.load(sdir / "survival_time.npy")
            event = np.load(sdir / "survival_event.npy")
            cox = cox_scores(X, time, event)
            scores = cox["scores"]
            weights = softmax(scores / max(args.temperature, args.eps))
            prior_seed = int(args.seed + idx * 1009 + stable_name_seed(regime))
            rng = np.random.default_rng(prior_seed)
            variants = {
                "raw_cox_prior": weights,
                "random_prior": softmax(rng.normal(size=len(weights))),
                "permuted_mapping": weights[rng.permutation(len(weights))],
                "inverse_prior": softmax((-scores) / max(args.temperature, args.eps)),
            }
            for prior_type, w in variants.items():
                odir = out_root / regime / gid / prior_type
                _, meta = save_prior(odir, prior_type, w, cox, args.temperature, prior_seed)
                entropy = float(-(w * np.log(w + args.eps)).sum())
                rows.append({
                    "graph_id": gid,
                    "regime": regime,
                    "prior_type": prior_type,
                    "temperature": args.temperature,
                    "lifelines_available": meta["lifelines_available"],
                    "cox_method": meta["cox_method"],
                    "cox_success_count": meta["cox_success_count"],
                    "cox_failure_count": meta["cox_failure_count"],
                    "cox_fallback": meta["cox_fallback"],
                    "fallback_reason": meta["fallback_reason"],
                    "entropy_weights": entropy,
                    "max_weight": float(np.max(w)),
                    "output_path": str(odir),
                })
    ensure_dir(out_root)
    pd.DataFrame(rows).to_csv(out_root / "prior_construction_summary.csv", index=False)
    print(f"built priors: {len(rows)}")


if __name__ == "__main__":
    main()
