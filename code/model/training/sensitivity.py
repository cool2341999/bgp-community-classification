"""
sensitivity.py — Unified sensitivity analysis for the model's four fixed input
limits.

Supported parameters (passed via --param):
  - max_path_len               -> Lmax
  - max_paths_per_comm         -> Nmax
  - max_origins_per_community  -> Omax
  - pairwise_top_k             -> K

For the chosen parameter, the SAME fixed config is run for every value in
--values using the SAME set of seeds (paired comparison), and metrics
(accuracy / macro-F1 / weighted-F1 / per-class F1) are aggregated as mean ± std.

Training body is unchanged — only the selected Config field is varied.
Reuses training.main.run_single_experiment for training and
training.run_multi_seed.summarize for aggregation.

Usage:
  python training/sensitivity.py --param max_paths_per_comm --values 8 16 32 48 64 \
      --n-seeds 10 --experiment-name nmax_sens --output-dir sensitivity_results
  python training/sensitivity.py --param pairwise_top_k --values 4 8 16 32 \
      --n-seeds 10 --output-dir sensitivity_results
"""

import sys
import os

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import json
import csv
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.config import Config
from training.main import run_single_experiment
from training.run_multi_seed import build_config, summarize

# Parameter registry: config field -> (paper symbol, x-axis label, default values).
PARAM_SPEC = {
    "max_path_len": {
        "symbol": "Lmax",
        "xlabel": "Lmax (max_path_len)",
        "default_values": [16, 32, 48, 64],
    },
    "max_paths_per_comm": {
        "symbol": "Nmax",
        "xlabel": "Nmax (max_paths_per_comm)",
        "default_values": [8, 16, 32, 48, 64],
    },
    "max_origins_per_community": {
        "symbol": "Omax",
        "xlabel": "Omax (max_origins_per_community)",
        "default_values": [8, 16, 24, 32],
    },
    "pairwise_top_k": {
        "symbol": "K",
        "xlabel": "K (pairwise_top_k)",
        "default_values": [4, 8, 16, 32],
    },
}

# Scalar metrics reported for the sensitivity curve (mean ± std).
CURVE_METRICS = ["accuracy", "macro_f1", "weighted_f1",
                 "ext_accuracy", "ext_macro_f1", "ext_weighted_f1"]


def flatten_summary(value, symbol, summary, int_classes, ext_classes):
    """Flatten one value's summary into a single CSV row."""
    row = {symbol: int(value)}
    for mkey, m in summary["metrics"].items():
        row[f"{mkey}_mean"] = m["mean"]
        row[f"{mkey}_std"] = m["std"]
    for c in int_classes:
        entry = summary["per_class"].get(c, {}).get("f1", {})
        row[f"int_{c}_f1_mean"] = entry.get("mean")
        row[f"int_{c}_f1_std"] = entry.get("std")
    for c in ext_classes:
        entry = summary["ext_per_class"].get(c, {}).get("f1", {})
        row[f"ext_{c}_f1_mean"] = entry.get("mean")
        row[f"ext_{c}_f1_std"] = entry.get("std")
    return row


def plot_sensitivity(values, symbol, xlabel, summaries, output_dir):
    """Plot each metric against the swept value with mean ± std error bars."""
    xs = list(values)
    for metric in CURVE_METRICS:
        means = [summaries[v]["metrics"][metric]["mean"] for v in values]
        stds = [summaries[v]["metrics"][metric]["std"] for v in values]
        plt.figure(figsize=(6, 4))
        plt.errorbar(xs, means, yerr=stds, marker="o", capsize=4, linestyle="-")
        plt.xlabel(xlabel)
        plt.ylabel(metric)
        plt.title(f"{symbol} sensitivity — {metric}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"sensitivity_{symbol}_{metric}.png"), dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--param", type=str, required=True, choices=sorted(PARAM_SPEC.keys()),
                        help="Config field to sweep (one of the four limits).")
    parser.add_argument("--values", type=int, nargs="+", default=None,
                        help="Values to test; defaults depend on --param.")
    parser.add_argument("--n-seeds", type=int, default=10,
                        help="Number of seeds (0 .. n-seeds-1) per value.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Explicit seed list (overrides --n-seeds).")
    parser.add_argument("--experiment-name", type=str, default="sensitivity",
                        help="Base experiment name.")
    parser.add_argument("--output-dir", type=str, default="sensitivity_results")
    parser.add_argument("--config-json", type=str, default=None,
                        help="Optional JSON file of Config overrides.")
    args = parser.parse_args()

    spec = PARAM_SPEC[args.param]
    symbol = spec["symbol"]
    xlabel = spec["xlabel"]
    values = args.values if args.values is not None else spec["default_values"]
    seeds = args.seeds if args.seeds is not None else list(range(args.n_seeds))
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Param: {args.param} ({symbol}), values: {values}, seeds: {seeds}")

    summaries = {}
    for v in values:
        print(f"\n{'=' * 70}\n  {symbol} = {v}\n{'=' * 70}")
        runs = []
        for s in seeds:
            cfg = build_config(s, f"{args.experiment_name}_{symbol}{v}", args.config_json)
            setattr(cfg, args.param, v)
            metrics = run_single_experiment(cfg)
            metrics[args.param] = v
            runs.append(metrics)

        with open(os.path.join(args.output_dir, f"runs_{symbol}{v}.json"), "w", encoding="utf-8") as f:
            json.dump(runs, f, indent=2)

        summary = summarize(runs)
        summaries[v] = summary
        with open(os.path.join(args.output_dir, f"summary_{symbol}{v}.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    # Collect class names across all values.
    int_classes = sorted({c for s in summaries.values() for c in s["per_class"]})
    ext_classes = sorted({c for s in summaries.values() for c in s["ext_per_class"]})

    # Combined table: one row per value.
    rows = [flatten_summary(v, symbol, summaries[v], int_classes, ext_classes) for v in values]
    with open(os.path.join(args.output_dir, f"sensitivity_{symbol}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Combined summaries JSON.
    with open(os.path.join(args.output_dir, f"sensitivity_{symbol}_summary.json"), "w", encoding="utf-8") as f:
        json.dump({str(v): summaries[v] for v in values}, f, indent=2)

    plot_sensitivity(values, symbol, xlabel, summaries, args.output_dir)

    # Print a compact comparison table.
    print("\n" + "=" * 70)
    print(f"  {symbol} SENSITIVITY SUMMARY (mean ± std)")
    print("=" * 70)
    header = f"  {symbol:>5s}  " + "  ".join(f"{m:>12s}" for m in ["accuracy", "macro_f1", "weighted_f1"])
    print(header)
    for v in values:
        m = summaries[v]["metrics"]
        print(f"  {v:5d}  {m['accuracy']['mean']}±{m['accuracy']['std']}  "
              f"{m['macro_f1']['mean']}±{m['macro_f1']['std']}  "
              f"{m['weighted_f1']['mean']}±{m['weighted_f1']['std']}")
    print("=" * 70)
    print(f"\n  Results saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
