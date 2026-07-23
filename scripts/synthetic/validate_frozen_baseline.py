import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frozen-root", default="frozen_spot_baseline")
    p.add_argument("--out-dir", default="synthetic_results/manifests")
    args = p.parse_args()
    frozen = Path(args.frozen_root)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    checks = {}
    required = {
        "frozen_root": frozen,
        "data_test": frozen / "data" / "test",
        "model": frozen / "model",
        "table2_spot_baseline": frozen / "table2_spot_baseline.csv",
    }
    for name, path in required.items():
        checks[name] = {"path": str(path), "exists": path.exists()}

    if not frozen.exists():
        raise FileNotFoundError(f"Missing frozen root: {frozen}")
    if not (frozen / "table2_spot_baseline.csv").exists():
        raise FileNotFoundError("Missing table2_spot_baseline.csv")
    baseline = pd.read_csv(frozen / "table2_spot_baseline.csv")
    checks["baseline_csv_rows"] = int(len(baseline))
    if len(baseline) == 0:
        raise ValueError("Frozen baseline CSV has no rows")

    graphs = sorted([g for g in (frozen / "data" / "test").glob("*") if g.is_dir()])
    graph_reports = []
    for g in graphs:
        files = {}
        for fname in ["X.npy", "D.txt", "B.txt", "cpag.pkl", "conf.json"]:
            files[fname] = (g / fname).exists()
        graph_reports.append({"graph_id": g.name, "path": str(g), "files": files})
        for fname in ["X.npy", "D.txt", "B.txt", "cpag.pkl"]:
            if not files[fname]:
                raise FileNotFoundError(f"{g} missing {fname}")

    manifest_path = out / "frozen_spot_baseline_sha256.csv"
    manifest_files = []
    manifest_files += [frozen / "table2_spot_baseline.csv", frozen / "spot_reproduction_results_baseline.csv", frozen / "reproduce_spot.py"]
    manifest_files += sorted([x for x in (frozen / "model").glob("*") if x.is_file()])
    for g in graphs:
        for fname in ["X.npy", "D.txt", "B.txt", "cpag.pkl", "conf.json"]:
            if (g / fname).exists():
                manifest_files.append(g / fname)

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        for file in sorted(set(manifest_files)):
            writer.writerow({
                "relative_path": str(file.relative_to(frozen)).replace("\\", "/"),
                "bytes": file.stat().st_size,
                "sha256": sha256_file(file),
            })

    report = {
        "valid": True,
        "checks": checks,
        "graph_count": len(graphs),
        "graphs": graph_reports,
        "manifest": str(manifest_path),
        "manifest_scope": "baseline CSVs, frozen models, and required per-test-graph files; large derived order feature files are intentionally excluded from smoke hashing",
    }
    with open(out / "frozen_baseline_validation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"valid": True, "graph_count": len(graphs)}, indent=2))


if __name__ == "__main__":
    main()
