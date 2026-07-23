import os
import pickle
import sys
import time
from pathlib import Path

_SYNTHETIC_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "synthetic"
if str(_SYNTHETIC_SCRIPTS) not in sys.path:
    sys.path.append(str(_SYNTHETIC_SCRIPTS))
from safe_import_paths import ensure_safe_import_paths

ensure_safe_import_paths()

import numpy as np
import pandas as pd
import xgboost as xgb

from baselines.sa_ml4s_dcd import Discovery


def _normalize01(M):
    M = np.asarray(M, dtype=float)
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(M, 0)
    vals = M[np.triu_indices_from(M, k=1)]
    if vals.size == 0:
        return M
    lo, hi = vals.min(), vals.max()
    if hi > lo:
        M = (M - lo) / (hi - lo)
    else:
        M = np.zeros_like(M)
    np.fill_diagonal(M, 0)
    return M


def _as_probability_matrix(M):
    """Return a finite symmetric score matrix clipped to [0, 1]."""
    M = np.asarray(M, dtype=float)
    M = np.nan_to_num(M, nan=0.0, posinf=1.0, neginf=0.0)
    M = 0.5 * (M + M.T)
    M = np.clip(M, 0.0, 1.0)
    np.fill_diagonal(M, 0.0)
    return M


def _quantile_calibrate(S_surv, S_base):
    """Monotonically map survival ranks to the SPOT posterior scale.

    Matching the marginal score distribution prevents a change in scale or
    density from masquerading as a survival-information gain. Only the
    pairwise ordering supplied by survival data is injected.
    """
    S_surv = np.asarray(S_surv, dtype=float)
    S_base = _as_probability_matrix(S_base)
    if S_surv.shape != S_base.shape:
        raise ValueError(f"Prior shape mismatch: base={S_base.shape}, survival={S_surv.shape}")
    d = S_base.shape[0]
    upper = np.triu_indices(d, k=1)
    source = np.nan_to_num(S_surv[upper], nan=0.0, posinf=0.0, neginf=0.0)
    target = np.sort(S_base[upper])
    if source.size == 0:
        return np.zeros_like(S_base)
    if np.ptp(source) <= np.finfo(float).eps:
        calibrated = np.full_like(source, float(np.mean(target)))
    else:
        order = np.argsort(source, kind="mergesort")
        calibrated = np.empty_like(source, dtype=float)
        calibrated[order] = target
    result = np.zeros_like(S_base)
    result[upper] = calibrated
    result[(upper[1], upper[0])] = calibrated
    return _as_probability_matrix(result)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    return np.log(p / (1.0 - p))


def _model_root():
    env = os.environ.get("SURVIVAL_SPOT_MODEL_ROOT")
    if env:
        return Path(env)
    frozen = Path("frozen_spot_baseline") / "model"
    if frozen.exists():
        return frozen
    return Path("model")


def _base_order_ml4s_soft(g_path, order):
    g_path = Path(g_path)
    X = np.load(g_path / "X.npy")
    feature = np.load(g_path / "order" / f"{order}_order_feature.npy")
    feat_X = feature[:, 3:]
    pair = feature[:, 1:3].astype(int)
    clf = xgb.XGBClassifier(use_label_encoder=False)
    clf.load_model(str(_model_root() / f"{order}_ml4s.model"))
    scores = clf.predict_proba(feat_X)[:, 1]
    S = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for idx, score in enumerate(scores):
        i, j = pair[idx]
        S[i, j] = float(score)
        S[j, i] = float(score)
    # Preserve the original SPOT posterior scale exactly. In particular,
    # alpha=0 must be the frozen SPOT baseline, not a min-max transformed
    # variant of it.
    return _as_probability_matrix(S)


def _fuse(S_base, S_surv, alpha, fusion, calibration="quantile"):
    S_base = _as_probability_matrix(S_base)
    if calibration == "quantile":
        S_surv = _quantile_calibrate(S_surv, S_base)
    elif calibration == "minmax":
        S_surv = _normalize01(S_surv)
    elif calibration == "none":
        S_surv = _as_probability_matrix(S_surv)
    else:
        raise ValueError(f"Unknown calibration: {calibration}")
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if fusion == "linear":
        S = (1 - alpha) * S_base + alpha * S_surv
    elif fusion == "logit":
        eps = 1e-6
        b = np.clip(S_base, eps, 1 - eps)
        s = np.clip(S_surv, eps, 1 - eps)
        S = _sigmoid((1 - alpha) * _logit(b) + alpha * _logit(s))
    else:
        raise ValueError(f"Unknown fusion: {fusion}")
    return _as_probability_matrix(S), S_surv


def _adaptive_edge_penalty(S_surv, alpha, gamma=1.0, min_weight=0.25, max_weight=4.0):
    """Construct mean-one adaptive L0 weights from survival support.

    High survival support receives a smaller penalty. Centering and
    normalizing the weights keeps the average regularization budget fixed,
    while multiplication by alpha makes alpha=0 exactly equivalent to SPOT.
    """
    S_surv = _as_probability_matrix(S_surv)
    d = S_surv.shape[0]
    upper = np.triu_indices(d, k=1)
    values = S_surv[upper]
    if values.size == 0 or alpha == 0 or gamma == 0:
        return np.ones_like(S_surv)
    centered = values - float(np.mean(values))
    scale = float(np.std(values))
    if scale > np.finfo(float).eps:
        centered = centered / scale
    weights = np.exp(-float(gamma) * float(alpha) * centered)
    weights = np.clip(weights, float(min_weight), float(max_weight))
    weights = weights / float(np.mean(weights))
    result = np.ones_like(S_surv)
    result[upper] = weights
    result[(upper[1], upper[0])] = weights
    np.fill_diagonal(result, 1.0)
    return result


def _admg_edge_counts(G):
    return len(G.di_edges) + len(G.bi_edges), len(G.di_edges), len(G.bi_edges)


def _top_edges_from_prior(S, k=None):
    d = S.shape[0]
    pairs = [(i, j, float(S[i, j])) for i in range(d) for j in range(i + 1, d)]
    pairs.sort(key=lambda x: x[2], reverse=True)
    if k is None:
        k = max(1, int(np.sum(S[np.triu_indices(d, k=1)] >= 0.5)))
    return {(i, j) for i, j, _ in pairs[: int(k)]}


def _save_debug(debug_dir, S_base, S_surv, S_fused, edge_penalty, G):
    debug_dir = Path(debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    np.save(debug_dir / "S_base.npy", S_base)
    np.save(debug_dir / "S_surv.npy", S_surv)
    np.save(debug_dir / "S_fused.npy", S_fused)
    np.save(debug_dir / "edge_penalty.npy", edge_penalty)
    with open(debug_dir / "estimated_admg.pkl", "wb") as f:
        pickle.dump(G, f)
    return {"debug_dir": str(debug_dir)}


def survival_order_ml4s_dcd_test(
    g_path,
    order=2,
    flag=True,
    survival_prior_path=None,
    alpha=0.2,
    fusion="linear",
    calibration="quantile",
    penalty_mode="hybrid",
    penalty_gamma=1.0,
    max_iter=100,
    num_restarts=1,
    optimizer_maxiter=None,
    max_rho_steps=None,
    output_debug=False,
):
    start = time.time()
    result = {
        "alpha": float(alpha),
        "fusion": fusion,
        "calibration": calibration,
        "penalty_mode": penalty_mode,
        "penalty_gamma": float(penalty_gamma),
        "max_iter": int(max_iter),
        "num_restarts": int(num_restarts),
        "optimizer_maxiter": optimizer_maxiter,
        "max_rho_steps": max_rho_steps,
        "prior_path": survival_prior_path,
        "runtime_sec": np.nan,
        "converged": False,
        "cyclic_warning_count": np.nan,
        "failure_message": "",
    }
    try:
        g_path = Path(g_path)
        if survival_prior_path is None:
            raise ValueError("survival_prior_path is required")
        X = np.load(g_path / "X.npy")
        S_base = _base_order_ml4s_soft(g_path, order)
        S_surv_raw = np.load(survival_prior_path)
        S_fused, S_surv = _fuse(S_base, S_surv_raw, alpha, fusion, calibration)
        edge_penalty = _adaptive_edge_penalty(S_surv, alpha, penalty_gamma)
        alpha0_equivalence = (
            bool(
                np.array_equal(S_fused, S_base)
                and np.array_equal(edge_penalty, np.ones_like(edge_penalty))
            )
            if float(alpha) == 0.0
            else None
        )
        if penalty_mode == "update_weight":
            optimization_skeleton = S_fused
            optimization_penalty = None
        elif penalty_mode == "weighted_l0":
            optimization_skeleton = S_base
            optimization_penalty = edge_penalty
        elif penalty_mode == "hybrid":
            optimization_skeleton = S_fused
            optimization_penalty = edge_penalty
        else:
            raise ValueError(
                "penalty_mode must be one of update_weight, weighted_l0, or hybrid"
            )

        if os.environ.get("SURVIVAL_SPOT_LIGHTWEIGHT_SMOKE") == "1":
            pred_edges = _top_edges_from_prior(optimization_skeleton)
            result.update({
                "edge_count": len(pred_edges),
                "directed_edge_count": np.nan,
                "bidirected_edge_count": np.nan,
                "runtime_sec": time.time() - start,
                "converged": np.nan,
                "lightweight_smoke": True,
                "alpha0_equivalence_verified": alpha0_equivalence,
                "_pred_edges": pred_edges,
                "_S_base": S_base,
                "_S_fused": S_fused,
                "_edge_penalty": edge_penalty,
            })
            return result

        learn = Discovery(lamda=0.05)
        data = pd.DataFrame(X, columns=[f"X{i+1}" for i in range(X.shape[1])])
        G = learn.discover_admg(
            data,
            admg_class="ancestral",
            verbose=False,
            skeleton=optimization_skeleton,
            max_iter=int(max_iter),
            num_restarts=int(num_restarts),
            skl_threshold=0.001,
            gt_pag=None,
            edge_penalty=optimization_penalty,
            optimizer_maxiter=optimizer_maxiter,
            max_rho_steps=max_rho_steps,
        )
        edge_count, directed_count, bidirected_count = _admg_edge_counts(G)
        result.update({
            "edge_count": edge_count,
            "directed_edge_count": directed_count,
            "bidirected_edge_count": bidirected_count,
            "runtime_sec": time.time() - start,
            "converged": bool(getattr(learn, "convergence_", False)),
            "alpha0_equivalence_verified": alpha0_equivalence,
            "_graph": G,
            "_S_base": S_base,
            "_S_fused": S_fused,
            "_edge_penalty": edge_penalty,
        })
        if output_debug:
            debug_root = Path("survival_spot_results") / "debug" / g_path.name / f"alpha_{alpha}_{fusion}"
            result["debug_paths"] = _save_debug(
                debug_root, S_base, S_surv, S_fused, edge_penalty, G
            )
        return result
    except Exception as exc:
        result["runtime_sec"] = time.time() - start
        result["failure_message"] = str(exc)
        if flag:
            raise
        return result
