import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYDEPS = ROOT.parent / "pydeps"
sys.path.insert(0, str(ROOT))
SYNTHETIC_SCRIPTS = ROOT / "scripts" / "synthetic"
if str(SYNTHETIC_SCRIPTS) not in sys.path:
    sys.path.append(str(SYNTHETIC_SCRIPTS))
if PYDEPS.exists():
    os.environ.setdefault("SURVIVAL_SPOT_PYDEPS", str(PYDEPS))
from safe_import_paths import ensure_safe_import_paths

ensure_safe_import_paths()
os.chdir(ROOT)

import dill
import numpy as np
import pandas as pd

from learn.gen_feature import Dataset
from learn.ml4s import order_train, prepare_next_order
from baselines.sa_ml4s_dcd import soft_order_ml4s_dcd_test
from utils.datagen import extract_instance, mag2pag, simulate_data, simulate_linear_sem, simulate_mag


NODE_CLASSES = {
    "vsmall": (5, 10),
    "small": (11, 20),
    "medium": (21, 50),
    "large": (51, 100),
    "vlarge": (101, 200),
}


def clean_generated(paths):
    for path in paths:
        if path.exists():
            shutil.rmtree(path)


def generate_split(split, node_class, count, graph_type, sample_size, seed):
    rng = np.random.default_rng(seed)
    base = ROOT / "data" / split
    base.mkdir(parents=True, exist_ok=True)
    lo, hi = NODE_CLASSES[node_class]

    for idx in range(count):
        # Match the paper: average indegree sampled from [1.0, 1.5],
        # bidirected edge rate sampled from 5%-15%, and 1000 samples.
        node_num = int(rng.integers(lo, hi))
        edge_num = int(node_num * (rng.random() * 0.5 + 1.0))
        bi_rate = float(0.05 + rng.random() * 0.10)
        g_path = base / f"{node_class}_{idx}"
        g_path.mkdir(parents=True, exist_ok=True)
        conf = {
            "node": node_num,
            "edge": edge_num,
            "bi": bi_rate,
            "path": str(g_path.as_posix()),
            "graph_type": graph_type,
            "sample_size": sample_size,
            "seed": seed,
        }
        with open(g_path / "conf.json", "w", encoding="utf-8") as f:
            json.dump(conf, f, indent=2)

        D, B = simulate_mag(node_num, edge_num, bi_rate, graph_type)
        np.savetxt(g_path / "D.txt", D, fmt="%i")
        np.savetxt(g_path / "B.txt", B, fmt="%i")
        extract_instance(D, B, str(g_path))
        beta, omega = simulate_linear_sem(D, B)
        X = simulate_data(beta, omega, sample_size)
        np.save(g_path / "X.npy", X)
        cpag = mag2pag(D, B)
        with open(g_path / "cpag.pkl", "wb") as f:
            dill.dump(cpag, f)
        print(f"generated {split}/{node_class}_{idx}: nodes={node_num}, edges={edge_num}, bi={bi_rate:.3f}")


def graph_paths(split):
    base = ROOT / "data" / split
    return sorted([p for p in base.iterdir() if p.is_dir()])


def parse_train_spec(spec):
    parsed = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid train spec item: {item}. Use class:count, for example large:10.")
        node_class, count = item.split(":", 1)
        node_class = node_class.strip()
        if node_class not in NODE_CLASSES:
            raise ValueError(f"Unknown node class: {node_class}")
        parsed.append((node_class, int(count)))
    if not parsed:
        raise ValueError("Empty train spec.")
    return parsed


def generate_order_features(order):
    for g_path in graph_paths("train") + graph_paths("test"):
        dataset = Dataset(str(g_path))
        if order == 1:
            dataset.prepare_zero_order()
        dataset.ml4s_gen_order_feature(order)
        print(f"features order={order}: {g_path}")


def run_spot(test_count, node_class, out_csv):
    rows = []
    for idx in range(test_count):
        np.random.seed(42)
        random.seed(42)
        g_path = ROOT / "data" / "test" / f"{node_class}_{idx}"
        result = soft_order_ml4s_dcd_test(str(g_path), 2, True)
        result["g"] = idx
        rows.append(result)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df)
    print("mean")
    print(df.mean(numeric_only=True))


def main():
    parser = argparse.ArgumentParser(description="Reproduce SPOT Table 2 SPOT row.")
    parser.add_argument("--train-count", type=int, default=None, help="Legacy shortcut; trains this many graphs with --node-class.")
    parser.add_argument("--train-spec", default="small:20", help="Comma-separated class:count pairs, e.g. medium:1000,large:1000.")
    parser.add_argument("--test-count", type=int, default=2)
    parser.add_argument("--node-class", default="small", choices=NODE_CLASSES, help="Legacy shortcut and default test class.")
    parser.add_argument("--test-node-class", default=None, choices=NODE_CLASSES)
    parser.add_argument("--graph-type", default="ER", choices=["ER", "SF", "BP"])
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-run", action="store_true")
    parser.add_argument("--out", default="spot_reproduction_results.csv")
    args = parser.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    (ROOT / "model").mkdir(exist_ok=True)

    if args.clean:
        clean_generated([ROOT / "data", ROOT / "model"])
        (ROOT / "model").mkdir(exist_ok=True)

    train_spec = [(args.node_class, args.train_count)] if args.train_count is not None else parse_train_spec(args.train_spec)
    test_node_class = args.test_node_class or args.node_class

    if not args.skip_data:
        seed_offset = 0
        for node_class, count in train_spec:
            generate_split("train", node_class, count, args.graph_type, args.sample_size, args.seed + seed_offset)
            seed_offset += 1000
        generate_split("test", test_node_class, args.test_count, args.graph_type, args.sample_size, args.seed + 10000)

    if not args.skip_train:
        generate_order_features(1)
        order_train(1)
        prepare_next_order(1, 0.5, True)
        generate_order_features(2)
        order_train(2)

    if not args.skip_run:
        run_spot(args.test_count, test_node_class, ROOT / args.out)


if __name__ == "__main__":
    main()
