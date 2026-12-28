"""
run_multi_seed.py — Run one fixed config N times with different random seeds,
then aggregate metrics (mean ± std) across runs.

Each run uses the SAME config but a DIFFERENT seed:
  - the seed drives the 0.7 / 0.15 / 0.15 random train / val / test split
    (passed into `split_dataset` via `cfg.seed`),
  - training uses early stopping on the validation split,
  - the held-out 0.15 test split is used for the reported metrics.

Outputs (under --output-dir):
  runs/run_seed{s}.json    full per-run metrics
  all_runs.json            list of all per-run metrics
  all_runs.csv             one row per run (flattened per-class columns)
  summary.json             mean ± std across runs (scalars + per-class)
  summary.csv              flat summary table (metric, mean, std)

Usage:
  python training/run_multi_seed.py --n-seeds 10 --experiment-name fixed_cfg
  python training/run_multi_seed.py --seeds 0 1 2 --experiment-name fixed_cfg
  python training/run_multi_seed.py --config-json ./configs/my_cfg.json --n-seeds 10
"""

import sys
import os
import json
import argparse
import csv

import numpy as np

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

from core.config import Config
from training.main import run_single_experiment


# Scalar metrics that appear at the top level of run_single_experiment's result.
SCALAR_KEYS = [
    "accuracy", "macro_f1", "weighted_f1", "best_val_f1",
    "ext_accuracy", "ext_macro_f1", "ext_weighted_f1",
]

PER_CLASS_SUBKEYS = ["precision", "recall", "f1", "support"]


def build_config(seed: int, experiment_name: str, config_json: str) -> Config:
    """Build a Config for one run: defaults + optional JSON overrides + seed."""
    cfg = Config()
    if config_json:
        with open(config_json, "r", encoding="utf-8") as f:
            overrides = json.load(f)
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                print(f"  [WARNING] Unknown config key ignored: {k}")
    cfg.seed = seed
    cfg.experiment_name = f"{experiment_name}_seed{seed}"
    return cfg


def _mean_std(values):
    """Return (mean, std) of numeric values, skipping None/NaN."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return None, None
    return round(float(arr.mean()), 4), round(float(arr.std()), 4)


def discover_classes(runs, key="per_class"):
    """Collect class names in first-seen order across all runs."""
    classes = []
    for r in runs:
        for c in r.get(key, {}):
            if c not in classes:
                classes.append(c)
    return classes


def summarize(runs) -> dict:
    """Aggregate scalar and per-class metrics into mean ± std."""
    n = len(runs)
    summary = {
        "n_runs": n,
        "seeds": [r.get("seed") for r in runs],
        "metrics": {},
        "per_class": {},
        "ext_per_class": {},
    }

    for key in SCALAR_KEYS:
        mean, std = _mean_std([r.get(key) for r in runs])
        summary["metrics"][key] = {"mean": mean, "std": std}

    for group, key in (("per_class", "per_class"), ("ext_per_class", "ext_per_class")):
        for c in discover_classes(runs, key=key):
            entry = {}
            for sub in PER_CLASS_SUBKEYS:
                mean, std = _mean_std(
                    [r.get(key, {}).get(c, {}).get(sub) for r in runs]
                )
                entry[sub] = {"mean": mean, "std": std}
            summary[group][c] = entry

    return summary


def flatten_run(run, int_classes, ext_classes) -> dict:
    """Flatten one run into a CSV-friendly row."""
    row = {
        "seed": run.get("seed"),
        "experiment_name": run.get("experiment_name"),
    }
    for key in SCALAR_KEYS:
        row[key] = run.get(key)
    for c in int_classes:
        pc = run.get("per_class", {}).get(c, {})
        row[f"int_{c}_precision"] = pc.get("precision")
        row[f"int_{c}_recall"] = pc.get("recall")
        row[f"int_{c}_f1"] = pc.get("f1")
        row[f"int_{c}_support"] = pc.get("support")
    for c in ext_classes:
        pc = run.get("ext_per_class", {}).get(c, {})
        row[f"ext_{c}_precision"] = pc.get("precision")
        row[f"ext_{c}_recall"] = pc.get("recall")
        row[f"ext_{c}_f1"] = pc.get("f1")
        row[f"ext_{c}_support"] = pc.get("support")
    return row


def write_all_runs_csv(runs, int_classes, ext_classes, path):
    rows = [flatten_run(r, int_classes, ext_classes) for r in runs]
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(summary, int_classes, ext_classes, path):
    """Write a long-format summary CSV: metric, group, class, mean, std."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "group", "class", "mean", "std"])
        for key, m in summary["metrics"].items():
            writer.writerow([key, "overall", "", m["mean"], m["std"]])
        for c, entry in summary["per_class"].items():
            for sub in PER_CLASS_SUBKEYS:
                writer.writerow([f"{sub}", "per_class", c, entry[sub]["mean"], entry[sub]["std"]])
        for c, entry in summary["ext_per_class"].items():
            for sub in PER_CLASS_SUBKEYS:
                writer.writerow([f"{sub}", "ext_per_class", c, entry[sub]["mean"], entry[sub]["std"]])


def print_summary(summary):
    print("\n" + "=" * 70)
    print(f"  MULTI-SEED SUMMARY  (n_runs={summary['n_runs']}, seeds={summary['seeds']})")
    print("=" * 70)
    print("  Overall metrics (mean ± std):")
    for key, m in summary["metrics"].items():
        print(f"    {key:20s} {m['mean']} ± {m['std']}")

    for group, key in (("per_class", "per_class"), ("ext_per_class", "ext_per_class")):
        print(f"\n  {group} F1 (mean ± std):")
        for c, entry in summary[key].items():
            f1 = entry["f1"]
            print(f"    {c:20s} {f1['mean']} ± {f1['std']}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-seeds", type=int, default=10,
                        help="Number of runs (seeds = 0 .. n-seeds-1).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seed list (overrides --n-seeds).")
    parser.add_argument("--experiment-name", type=str, default="multi_seed",
                        help="Base experiment name; checkpoints named <name>_seed{s}.")
    parser.add_argument("--output-dir", type=str, default="multi_seed_results",
                        help="Directory for per-run + summary outputs.")
    parser.add_argument("--config-json", type=str, default=None,
                        help="Optional JSON file of Config overrides.")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else list(range(args.n_seeds))

    runs_dir = os.path.join(args.output_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    runs = []
    for seed in seeds:
        cfg = build_config(seed, args.experiment_name, args.config_json)
        print(f"\n{'=' * 70}\n  RUN seed={seed}  experiment={cfg.experiment_name}\n{'=' * 70}")
        metrics = run_single_experiment(cfg)
        runs.append(metrics)
        run_path = os.path.join(runs_dir, f"run_seed{seed}.json")
        with open(run_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"  [saved] {run_path}")

    with open(os.path.join(args.output_dir, "all_runs.json"), "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)

    summary = summarize(runs)
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    int_classes = discover_classes(runs, key="per_class")
    ext_classes = discover_classes(runs, key="ext_per_class")
    write_all_runs_csv(runs, int_classes, ext_classes, os.path.join(args.output_dir, "all_runs.csv"))
    write_summary_csv(summary, int_classes, ext_classes, os.path.join(args.output_dir, "summary.csv"))

    print_summary(summary)
    print(f"\n  Results saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
