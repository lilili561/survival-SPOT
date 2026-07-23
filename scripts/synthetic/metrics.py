import json
import math
import os
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np


NA = np.nan


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path, obj):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def failure_record(method, graph_id="", regime="", prior_type="", alpha=NA, exc=None):
    return {
        "method": method,
        "graph_id": graph_id,
        "regime": regime,
        "prior_type": prior_type,
        "alpha": alpha,
        "failure_message": "" if exc is None else str(exc),
        "traceback": "" if exc is None else traceback.format_exc(),
    }


def pair_key(i, j):
    i, j = int(i), int(j)
    return (i, j) if i < j else (j, i)


def all_pairs(d):
    return {pair_key(i, j) for i in range(d) for j in range(i + 1, d)}


def load_true_graph_edges(g_path):
    g_path = Path(g_path)
    D = np.loadtxt(g_path / "D.txt")
    B = np.loadtxt(g_path / "B.txt")
    if D.ndim == 0:
        D = D.reshape((1, 1))
    if B.ndim == 0:
        B = B.reshape((1, 1))
    d = int(D.shape[0])
    skeleton_edges = set()
    directed_edges = set()
    bidirected_edges = set()
    for i in range(d):
        for j in range(d):
            if i == j:
                continue
            if D[i, j] != 0:
                directed_edges.add((int(i), int(j)))
                skeleton_edges.add(pair_key(i, j))
            if B[i, j] != 0:
                bidirected_edges.add(pair_key(i, j))
                skeleton_edges.add(pair_key(i, j))
    return skeleton_edges, directed_edges, bidirected_edges, d


def parse_prediction_edges(result):
    warnings = []
    if result is None:
        return set(), ["prediction result is None"]
    if isinstance(result, np.ndarray):
        if result.ndim != 2 or result.shape[0] != result.shape[1]:
            return set(), ["prediction matrix is not square"]
        edges = {pair_key(i, j) for i in range(result.shape[0]) for j in range(i + 1, result.shape[1]) if result[i, j] != 0 or result[j, i] != 0}
        return edges, warnings
    if isinstance(result, (list, tuple, set)):
        edges = set()
        for item in result:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                edges.add(pair_key(item[0], item[1]))
        return edges, warnings
    if isinstance(result, dict):
        if "edges" in result:
            return parse_prediction_edges(result["edges"])
        if "adjacency" in result:
            return parse_prediction_edges(np.asarray(result["adjacency"]))
        warnings.append("only metrics are available; no prediction edges found")
    return set(), warnings


def safe_div(a, b):
    return NA if b == 0 else a / b


def prf(tp, pred_count, true_count):
    # Match the original SPOT PAG evaluator: an empty prediction has
    # precision/TPR/F1=0 and FDR=1 rather than propagating NaN into tables.
    precision = 0.0 if pred_count == 0 else tp / pred_count
    recall = 0.0 if true_count == 0 else tp / true_count
    f1 = (
        0.0
        if precision + recall == 0
        else 2 * precision * recall / (precision + recall)
    )
    fdr = 1.0 - precision
    return precision, recall, f1, fdr


def skeleton_metrics(pred_edges, true_edges):
    pred_edges = set(pred_edges)
    true_edges = set(true_edges)
    tp = len(pred_edges & true_edges)
    precision, recall, f1, fdr = prf(tp, len(pred_edges), len(true_edges))
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fdr": fdr,
        "global_skeleton_f1": f1,
        "global_skeleton_tpr": recall,
        "global_skeleton_fdr": fdr,
        "edge_count": len(pred_edges),
        "true_edge_count": len(true_edges),
        "tp": tp,
    }


def module_pairs(module):
    module = sorted([int(x) for x in module])
    return {pair_key(i, j) for i, j in combinations(module, 2)}


def one_hop_pairs(module, true_edges):
    module = set(int(x) for x in module)
    neighbors = set(module)
    for i, j in true_edges:
        if i in module or j in module:
            neighbors.add(i)
            neighbors.add(j)
    return {pair_key(i, j) for i, j in combinations(sorted(neighbors), 2)}


def module_edge_metrics(pred_edges, true_edges, module, d=None):
    pred_edges = set(pred_edges)
    true_edges = set(true_edges)
    mpairs = module_pairs(module)
    true_module_edges = true_edges & mpairs
    pred_module_edges = pred_edges & mpairs
    tp = len(pred_module_edges & true_module_edges)
    precision, recall, f1, fdr = prf(tp, len(pred_module_edges), len(true_module_edges))
    global_pair_count = d * (d - 1) / 2 if d else NA
    module_density = safe_div(len(true_module_edges), len(mpairs))
    global_density = safe_div(len(true_edges), global_pair_count) if d else NA
    enrichment = safe_div(module_density, global_density) if global_density and np.isfinite(global_density) else NA
    hop_pairs = one_hop_pairs(module, true_edges)
    hop_true = true_edges & hop_pairs
    hop_pred = pred_edges & hop_pairs
    hop_tp = len(hop_true & hop_pred)
    hop_p, hop_r, hop_f1, hop_fdr = prf(
        hop_tp, len(hop_pred), len(hop_true)
    )
    return {
        "module_edge_precision": precision,
        "module_edge_recall": recall,
        "module_edge_f1": f1,
        "module_edge_fdr": fdr,
        "module_skeleton_f1": f1,
        "module_skeleton_tpr": recall,
        "module_skeleton_fdr": fdr,
        "module_pred_edge_count": len(pred_module_edges),
        "module_true_edge_count": len(true_module_edges),
        "module_pair_count": len(mpairs),
        "module_edge_enrichment": enrichment,
        "module_density": module_density,
        "global_density": global_density,
        "one_hop_module_edge_precision": hop_p,
        "one_hop_module_edge_recall": hop_r,
        "one_hop_module_edge_f1": hop_f1,
        "one_hop_module_edge_fdr": hop_fdr,
        "onehop_skeleton_f1": hop_f1,
        "onehop_skeleton_tpr": hop_r,
        "onehop_skeleton_fdr": hop_fdr,
    }


def hub_module_overlap_at_k(scores, module, k=10):
    scores = np.asarray(scores)
    if scores.ndim == 2:
        node_scores = scores.sum(axis=0)
    else:
        node_scores = scores
    k = min(int(k), len(node_scores))
    top = set(np.argsort(-node_scores)[:k].tolist())
    module = set(int(x) for x in module)
    return safe_div(len(top & module), min(k, len(module)))


def matrix_pair_scores(S):
    S = np.asarray(S, dtype=float)
    return {pair_key(i, j): float(S[i, j]) for i in range(S.shape[0]) for j in range(i + 1, S.shape[1])}


def mean_score(pair_scores, pairs):
    vals = [pair_scores[p] for p in pairs if p in pair_scores and np.isfinite(pair_scores[p])]
    return NA if not vals else float(np.mean(vals))


def _binary_metrics(y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    mask = np.isfinite(y_score)
    y_true, y_score = y_true[mask], y_score[mask]
    if len(set(y_true.tolist())) < 2:
        return NA, NA
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))
    except Exception:
        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(y_score)) + 1
        pos = y_true == 1
        n_pos = int(pos.sum())
        n_neg = len(y_true) - n_pos
        auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        return float(auc), NA


def prior_metrics(S, module, true_edges):
    S = np.asarray(S, dtype=float)
    d = S.shape[0]
    pairs = all_pairs(d)
    mpairs = module_pairs(module)
    outside_pairs = {p for p in pairs if p[0] not in module and p[1] not in module}
    true_module_edges = set(true_edges) & mpairs
    module_nonedges = mpairs - set(true_edges)
    pair_scores = matrix_pair_scores(S)
    y_module, s_module = [], []
    y_edge, s_edge = [], []
    for p in pairs:
        score = pair_scores.get(p, NA)
        y_module.append(1 if p in mpairs else 0)
        s_module.append(score)
        y_edge.append(1 if p in true_module_edges else 0)
        s_edge.append(score)
    module_auc, module_auprc = _binary_metrics(y_module, s_module)
    edge_auc, edge_auprc = _binary_metrics(y_edge, s_edge)
    module_mean = mean_score(pair_scores, mpairs)
    outside_mean = mean_score(pair_scores, outside_pairs)
    true_module_edge_mean = mean_score(pair_scores, true_module_edges)
    module_nonedge_mean = mean_score(pair_scores, module_nonedges)
    return {
        "module_pair_score_mean": module_mean,
        "outside_pair_score_mean": outside_mean,
        "module_prioritization_gap": module_mean - outside_mean if np.isfinite(module_mean) and np.isfinite(outside_mean) else NA,
        "true_module_edge_score_mean": true_module_edge_mean,
        "module_nonedge_score_mean": module_nonedge_mean,
        "true_vs_nonedge_inside_module_gap": true_module_edge_mean - module_nonedge_mean if np.isfinite(true_module_edge_mean) and np.isfinite(module_nonedge_mean) else NA,
        "module_pair_auroc": module_auc,
        "module_pair_auprc": module_auprc,
        "true_module_edge_auroc": edge_auc,
        "true_module_edge_auprc": edge_auprc,
        "n_module_pairs": len(mpairs),
        "n_true_module_edges": len(true_module_edges),
        "theory_warning": "S_surv is module-prioritizing; it may up-weight true and false pairs inside M.",
    }


def summarize_numeric(rows, group_cols):
    try:
        import pandas as pd
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric = [c for c in numeric if c not in group_cols]
        parts = []
        for keys, grp in df.groupby(group_cols, dropna=False):
            rec = {}
            if not isinstance(keys, tuple):
                keys = (keys,)
            for c, v in zip(group_cols, keys):
                rec[c] = v
            for c in numeric:
                vals = grp[c].dropna().astype(float)
                rec[f"{c}_mean"] = vals.mean() if len(vals) else NA
                rec[f"{c}_std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0 if len(vals) == 1 else NA
                rec[f"{c}_median"] = vals.median() if len(vals) else NA
                rec[f"{c}_n"] = int(len(vals))
            parts.append(rec)
        return pd.DataFrame(parts)
    except Exception:
        return []


def bootstrap_ci(values, n_boot=500, seed=123):
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return NA, NA
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, len(vals), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_tests(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    out = {"paired_n": int(len(a)), "paired_t_p": NA, "wilcoxon_p": NA, "wins": 0, "ties": 0, "losses": 0}
    if len(a) == 0:
        return out
    diff = a - b
    out["wins"] = int((diff > 0).sum())
    out["ties"] = int((diff == 0).sum())
    out["losses"] = int((diff < 0).sum())
    try:
        from scipy.stats import ttest_rel, wilcoxon
        if len(a) > 1:
            out["paired_t_p"] = float(ttest_rel(a, b, nan_policy="omit").pvalue)
        if len(a) > 0 and np.any(diff != 0):
            out["wilcoxon_p"] = float(wilcoxon(a, b).pvalue)
    except Exception:
        pass
    return out
