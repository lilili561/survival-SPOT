import argparse
import hashlib
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import ensure_dir, load_true_graph_edges


def standardize(v):
    v = np.asarray(v, dtype=float)
    s = v.std()
    return (v - v.mean()) / (s if s > 0 else 1.0)


def adjacency_from_edges(edges, d):
    adj = {i: set() for i in range(d)}
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    return adj


def density(nodes, edges):
    nodes = set(nodes)
    if len(nodes) < 2:
        return 0.0
    pairs = len(nodes) * (len(nodes) - 1) / 2
    inside = sum(1 for i, j in edges if i in nodes and j in nodes)
    return inside / pairs


def bfs_module(edges, d, rng, min_size, max_size):
    adj = adjacency_from_edges(edges, d)
    global_density = density(range(d), edges)
    candidates = sorted(range(d), key=lambda x: len(adj[x]), reverse=True)
    rng.shuffle(candidates)
    target = int(rng.integers(min_size, max_size + 1))
    best = None
    best_density = -1
    for seed in candidates[: min(len(candidates), 30)]:
        seen = {seed}
        q = deque([seed])
        while q and len(seen) < target:
            cur = q.popleft()
            nbrs = list(adj[cur])
            rng.shuffle(nbrs)
            for nb in nbrs:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
                if len(seen) >= target:
                    break
        if len(seen) < min_size:
            extra = [i for i in range(d) if i not in seen]
            rng.shuffle(extra)
            seen.update(extra[: min_size - len(seen)])
        den = density(seen, edges)
        if den > best_density:
            best = sorted(seen)
            best_density = den
        if den > global_density:
            return sorted(seen), den, global_density
    return sorted(best), best_density, global_density


def random_genes(d, size, rng, exclude=None):
    exclude = set(exclude or [])
    choices = [i for i in range(d) if i not in exclude]
    if len(choices) < size:
        choices = list(range(d))
    return sorted(rng.choice(choices, size=size, replace=False).astype(int).tolist())


def dispersed_genes(d, size, edges, rng):
    adj = adjacency_from_edges(edges, d)
    chosen = []
    candidates = list(range(d))
    rng.shuffle(candidates)
    for node in candidates:
        if all(node not in adj[c] for c in chosen):
            chosen.append(node)
        if len(chosen) == size:
            break
    if len(chosen) < size:
        for node in candidates:
            if node not in chosen:
                chosen.append(node)
            if len(chosen) == size:
                break
    return sorted(chosen)


def censor_times(T, censoring_rate, rng):
    if censoring_rate <= 0:
        C = np.full_like(T, T.max() + 1)
    else:
        scale = np.quantile(T, max(0.05, min(0.95, 1 - censoring_rate)))
        C = rng.exponential(scale=max(scale, 1e-8), size=len(T))
    observed = np.minimum(T, C)
    event = (T <= C).astype(int)
    return observed, event


def survival_from_genes(X, genes, rng, effect_scale, lambda0, censoring_rate):
    if len(genes) == 0:
        eta = rng.normal(size=X.shape[0])
        beta = np.zeros(X.shape[1])
    else:
        beta_vals = rng.uniform(0.5, 1.0, size=len(genes)) * rng.choice([-1, 1], size=len(genes))
        beta = np.zeros(X.shape[1])
        beta[genes] = beta_vals
        eta = standardize(X[:, genes] @ beta_vals)
    hazard = lambda0 * np.exp(effect_scale * eta)
    U = rng.uniform(1e-12, 1, size=X.shape[0])
    T = -np.log(U) / np.maximum(hazard, 1e-12)
    observed, event = censor_times(T, censoring_rate, rng)
    return observed, event, eta, beta


def graph_id(node_class, idx):
    return f"{node_class}_{idx}"


def stable_name_seed(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "little")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--out-dir", default="synthetic_results/survival_data")
    p.add_argument("--node-class", default="large")
    p.add_argument("--graph-count", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--module-size-min", type=int, default=5)
    p.add_argument("--module-size-max", type=int, default=10)
    p.add_argument("--censoring-rate", type=float, default=0.30)
    p.add_argument("--effect-scale", type=float, default=1.0)
    p.add_argument("--lambda0", type=float, default=0.01)
    p.add_argument("--regimes", nargs="+", default=["module_aligned", "random_gene", "null", "shuffled", "misleading", "weak_signal", "dispersed_gene"])
    args = p.parse_args()

    frozen = Path(args.frozen_root)
    out_root = Path(args.out_dir)
    ensure_dir(out_root)
    rows = []
    for idx in range(args.graph_count):
        gid = graph_id(args.node_class, idx)
        g_path = frozen / "data" / "test" / gid
        X = np.load(g_path / "X.npy")
        true_edges, _, _, d = load_true_graph_edges(g_path)
        base_rng = np.random.default_rng(args.seed + idx * 9973)
        module, module_density, global_density = bfs_module(true_edges, d, base_rng, args.module_size_min, args.module_size_max)
        size = len(module)
        for regime in args.regimes:
            rng = np.random.default_rng(args.seed + idx * 9973 + stable_name_seed(regime))
            selected = list(module)
            effect = args.effect_scale
            source_module = list(module)
            if regime == "random_gene":
                selected = random_genes(d, size, rng)
                source_module = selected
            elif regime == "null":
                selected = []
            elif regime == "misleading":
                selected = random_genes(d, size, rng, exclude=module)
            elif regime == "weak_signal":
                effect = 0.25
            elif regime == "dispersed_gene":
                selected = dispersed_genes(d, size, true_edges, rng)
                source_module = selected

            if regime == "null":
                eta = rng.normal(size=X.shape[0])
                beta = np.zeros(d)
                T = rng.exponential(scale=1.0 / args.lambda0, size=X.shape[0])
                observed, event = censor_times(T, args.censoring_rate, rng)
            else:
                observed, event, eta, beta = survival_from_genes(X, selected, rng, effect, args.lambda0, args.censoring_rate)
                if regime == "shuffled":
                    perm = rng.permutation(len(observed))
                    observed, event = observed[perm], event[perm]

            out = out_root / regime / gid
            ensure_dir(out)
            np.save(out / "survival_time.npy", observed)
            np.save(out / "survival_event.npy", event)
            np.save(out / "survival_eta.npy", eta)
            np.save(out / "selected_genes.npy", np.asarray(selected, dtype=int))
            np.save(out / "beta.npy", beta)
            metadata = {
                "graph_id": gid,
                "regime": regime,
                "hidden_module": module,
                "selected_genes": selected,
                "source_module_for_generation": source_module,
                "module_size": len(module),
                "module_density": module_density,
                "global_density": global_density,
                "effect_scale": effect,
                "censoring_rate_requested": args.censoring_rate,
                "lambda0": args.lambda0,
                "seed": int(args.seed + idx * 9973 + stable_name_seed(regime)),
                "note": "hidden_module is for oracle evaluation only; prior construction must not read it.",
            }
            (out / "survival_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            rows.append({
                "graph_id": gid,
                "regime": regime,
                "n": X.shape[0],
                "d": d,
                "event_rate": float(event.mean()),
                "censoring_rate": float(1 - event.mean()),
                "selected_genes": " ".join(map(str, selected)),
                "module_size": len(module),
                "module_density": module_density,
                "global_density": global_density,
                "effect_scale": effect,
                "seed": int(args.seed + idx * 9973 + stable_name_seed(regime)),
                "path": str(out),
            })
    pd.DataFrame(rows).to_csv(out_root / "survival_generation_summary.csv", index=False)
    print(f"generated survival rows: {len(rows)}")


if __name__ == "__main__":
    main()
