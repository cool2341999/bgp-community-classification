"""
truncation_stats.py — Quantify how often the model's fixed input limits truncate
the available observations.

Fixed limits (matching core/config.py + core/model.py):
  - Lmax (max_path_len):            each AS path truncated to Lmax ASNs
  - Nmax (max_paths_per_comm):      on/off path sets sampled down to Nmax
  - Omax (max_origins_per_community): common origins truncated to Omax
  - K    (pairwise_top_k):          on/off paths per common origin truncated to K

This script reads the RAW community CSV and parses paths WITHOUT truncation, so
the true pre-truncation lengths / counts can be compared against each limit.
It does NOT modify any training code.

Usage:
  python analysis/truncation_stats.py \
      --data-path /path/to/train.csv \
      --output-dir ./truncation_stats \
      --max-path-len 32 --max-paths 32 --max-origins 16 --pairwise-top-k 8
"""

import sys
import os

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import re
import csv
import json
import argparse
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from core.config import Config


def parse_paths_raw(path_str):
    """Parse a '|'-separated path set WITHOUT length truncation.

    Mirrors core/data_utils.parse_path_string, but keeps full path lengths.
    Each path is reversed (origin first) and paths with < 2 ASNs are dropped,
    matching the model pipeline. The origin AS is path[0] after reversal.
    """
    paths = []
    if pd.isna(path_str) or not path_str:
        return paths
    for item in str(path_str).split("|"):
        cleaned = re.sub(r"\{[^}]*\}", "", item).strip()
        if not cleaned:
            continue
        try:
            nodes = list(map(int, cleaned.split()))
        except ValueError:
            continue
        nodes = nodes[::-1]  # reverse so origin is first (same as model)
        if len(nodes) >= 2:
            paths.append(nodes)
    return paths


def analyze(data_path, Lmax, Nmax, Omax, K):
    df = pd.read_csv(data_path)

    n_communities = len(df)
    n_paths_total = 0
    n_paths_trunc_len = 0
    n_comm_trunc_nmax = 0
    n_comm_with_common = 0
    n_comm_trunc_omax = 0
    n_origin_pairs_total = 0
    n_origin_pairs_trunc_k = 0

    path_len_dist = []
    paths_per_community = []            # (community, on_count, off_count)
    common_origins_per_community = []   # (community, n_common_origins)
    paths_per_origin = []               # (community, origin, n_on, n_off)

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Analyzing truncation"):
        community = str(row.get("community", ""))
        on_paths = parse_paths_raw(row.get("on_path_set", ""))
        off_paths = parse_paths_raw(row.get("off_path_set", ""))

        paths_per_community.append((community, len(on_paths), len(off_paths)))

        # Nmax: path-set size truncation (community level)
        if len(on_paths) > Nmax or len(off_paths) > Nmax:
            n_comm_trunc_nmax += 1

        # Lmax: per-path length truncation (path level)
        for p in on_paths + off_paths:
            n_paths_total += 1
            path_len_dist.append(len(p))
            if len(p) > Lmax:
                n_paths_trunc_len += 1

        # Omax / K: origin-level truncation
        origin_on = defaultdict(int)
        origin_off = defaultdict(int)
        for p in on_paths:
            origin_on[p[0]] += 1
        for p in off_paths:
            origin_off[p[0]] += 1

        common = set(origin_on) & set(origin_off)
        common_origins_per_community.append((community, len(common)))
        if common:
            n_comm_with_common += 1
        if len(common) > Omax:
            n_comm_trunc_omax += 1

        for o in common:
            paths_per_origin.append((community, o, origin_on[o], origin_off[o]))
            n_origin_pairs_total += 1
            if origin_on[o] > K or origin_off[o] > K:
                n_origin_pairs_trunc_k += 1

    stats = {
        "n_communities": int(n_communities),
        "n_paths_total": int(n_paths_total),
        "Lmax": {
            "threshold": int(Lmax),
            "truncated_paths": int(n_paths_trunc_len),
            "total_paths": int(n_paths_total),
            "truncation_rate": round(n_paths_trunc_len / n_paths_total, 6) if n_paths_total else 0.0,
        },
        "Nmax": {
            "threshold": int(Nmax),
            "truncated_communities": int(n_comm_trunc_nmax),
            "total_communities": int(n_communities),
            "truncation_rate": round(n_comm_trunc_nmax / n_communities, 6) if n_communities else 0.0,
        },
        "Omax": {
            "threshold": int(Omax),
            "truncated_communities": int(n_comm_trunc_omax),
            "communities_with_common_origin": int(n_comm_with_common),
            "truncation_rate_all_communities": round(n_comm_trunc_omax / n_communities, 6) if n_communities else 0.0,
            "truncation_rate_among_common": round(n_comm_trunc_omax / n_comm_with_common, 6) if n_comm_with_common else 0.0,
        },
        "K": {
            "threshold": int(K),
            "truncated_origin_pairs": int(n_origin_pairs_trunc_k),
            "total_origin_pairs": int(n_origin_pairs_total),
            "truncation_rate": round(n_origin_pairs_trunc_k / n_origin_pairs_total, 6) if n_origin_pairs_total else 0.0,
        },
    }
    dists = {
        "path_length": path_len_dist,
        "paths_per_community": paths_per_community,
        "common_origins_per_community": common_origins_per_community,
        "paths_per_origin": paths_per_origin,
    }
    return stats, dists


def write_csv(stats, path):
    rows = [
        ["Lmax_path_length", "path", stats["Lmax"]["threshold"],
         stats["Lmax"]["truncated_paths"], stats["Lmax"]["total_paths"], stats["Lmax"]["truncation_rate"]],
        ["Nmax_paths_per_community", "community", stats["Nmax"]["threshold"],
         stats["Nmax"]["truncated_communities"], stats["Nmax"]["total_communities"], stats["Nmax"]["truncation_rate"]],
        ["Omax_common_origins", "community", stats["Omax"]["threshold"],
         stats["Omax"]["truncated_communities"], stats["Omax"]["communities_with_common_origin"], stats["Omax"]["truncation_rate_among_common"]],
        ["K_paths_per_origin", "origin_pair", stats["K"]["threshold"],
         stats["K"]["truncated_origin_pairs"], stats["K"]["total_origin_pairs"], stats["K"]["truncation_rate"]],
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["limit", "level", "threshold", "truncated_count", "total_count", "truncation_rate"])
        w.writerows(rows)


def _bins(values):
    if not values:
        return 10
    return min(80, int(max(values)) + 1)


def write_distribution_csvs(dists, output_dir):
    """Persist the raw distribution data for all four limits."""
    with open(os.path.join(output_dir, "dist_path_length.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path_length"])
        for v in dists["path_length"]:
            w.writerow([v])

    with open(os.path.join(output_dir, "dist_paths_per_community.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["community", "on_count", "off_count"])
        w.writerows(dists["paths_per_community"])

    with open(os.path.join(output_dir, "dist_common_origins_per_community.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["community", "n_common_origins"])
        w.writerows(dists["common_origins_per_community"])

    with open(os.path.join(output_dir, "dist_paths_per_origin.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["community", "origin", "n_on", "n_off"])
        w.writerows(dists["paths_per_origin"])


def plot_distributions(dists, Lmax, Nmax, Omax, K, output_dir):
    path_len_dist = dists["path_length"]
    on_count_dist = [r[1] for r in dists["paths_per_community"]]
    off_count_dist = [r[2] for r in dists["paths_per_community"]]
    common_origins = [r[1] for r in dists["common_origins_per_community"]]
    n_on_per_origin = [r[2] for r in dists["paths_per_origin"]]
    n_off_per_origin = [r[3] for r in dists["paths_per_origin"]]

    # Path length distribution with Lmax marker
    plt.figure(figsize=(7, 4))
    plt.hist(path_len_dist, bins=_bins(path_len_dist), alpha=0.7, color="steelblue")
    plt.axvline(x=Lmax, color="red", linestyle="--", label=f"Lmax={Lmax}")
    plt.xlabel("Path length (ASNs)")
    plt.ylabel("Count")
    plt.title("AS-path length distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "path_length_dist.png"), dpi=300)
    plt.close()

    # Paths-per-community distribution with Nmax marker
    plt.figure(figsize=(7, 4))
    plt.hist(on_count_dist, bins=_bins(on_count_dist), alpha=0.6, color="steelblue", label="on-path set")
    plt.hist(off_count_dist, bins=_bins(off_count_dist), alpha=0.6, color="darkorange", label="off-path set")
    plt.axvline(x=Nmax, color="red", linestyle="--", label=f"Nmax={Nmax}")
    plt.xlabel("Paths per community")
    plt.ylabel("Count")
    plt.title("Paths-per-community distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "paths_per_community_dist.png"), dpi=300)
    plt.close()

    # Common origins per community with Omax marker
    plt.figure(figsize=(7, 4))
    plt.hist(common_origins, bins=_bins(common_origins), alpha=0.7, color="seagreen")
    plt.axvline(x=Omax, color="red", linestyle="--", label=f"Omax={Omax}")
    plt.xlabel("Common origins per community")
    plt.ylabel("Count")
    plt.title("Common-origins-per-community distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "common_origins_per_community_dist.png"), dpi=300)
    plt.close()

    # Paths per origin with K marker (on / off separately)
    plt.figure(figsize=(7, 4))
    plt.hist(n_on_per_origin, bins=_bins(n_on_per_origin), alpha=0.6, color="steelblue", label="on paths per origin")
    plt.hist(n_off_per_origin, bins=_bins(n_off_per_origin), alpha=0.6, color="darkorange", label="off paths per origin")
    plt.axvline(x=K, color="red", linestyle="--", label=f"K={K}")
    plt.xlabel("Paths per origin")
    plt.ylabel("Count")
    plt.title("Paths-per-origin distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "paths_per_origin_dist.png"), dpi=300)
    plt.close()


def print_report(stats):
    print("\n" + "=" * 70)
    print("  TRUNCATION STATISTICS")
    print("=" * 70)
    print(f"  Communities: {stats['n_communities']}   Total paths: {stats['n_paths_total']}")
    print(f"  Lmax={stats['Lmax']['threshold']:>3d}  truncated paths: "
          f"{stats['Lmax']['truncated_paths']}/{stats['Lmax']['total_paths']} "
          f"({stats['Lmax']['truncation_rate']:.4%})")
    print(f"  Nmax={stats['Nmax']['threshold']:>3d}  truncated communities: "
          f"{stats['Nmax']['truncated_communities']}/{stats['Nmax']['total_communities']} "
          f"({stats['Nmax']['truncation_rate']:.4%})")
    print(f"  Omax={stats['Omax']['threshold']:>3d}  truncated communities: "
          f"{stats['Omax']['truncated_communities']}/{stats['Omax']['communities_with_common_origin']} "
          f"(rate among common={stats['Omax']['truncation_rate_among_common']:.4%}, "
          f"rate among all={stats['Omax']['truncation_rate_all_communities']:.4%})")
    print(f"  K={stats['K']['threshold']:>3d}     truncated origin pairs: "
          f"{stats['K']['truncated_origin_pairs']}/{stats['K']['total_origin_pairs']} "
          f"({stats['K']['truncation_rate']:.4%})")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=str, default=None,
                        help="Community CSV (community, on_path_set, off_path_set). Default: Config.comm_path.")
    parser.add_argument("--output-dir", type=str, default="truncation_stats")
    parser.add_argument("--max-path-len", type=int, default=32, dest="Lmax")
    parser.add_argument("--max-paths", type=int, default=32, dest="Nmax")
    parser.add_argument("--max-origins", type=int, default=16, dest="Omax")
    parser.add_argument("--pairwise-top-k", type=int, default=8, dest="K")
    args = parser.parse_args()

    data_path = args.data_path or Config().comm_path
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Data path: {data_path}")
    stats, dists = analyze(data_path, args.Lmax, args.Nmax, args.Omax, args.K)

    with open(os.path.join(args.output_dir, "truncation_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    write_csv(stats, os.path.join(args.output_dir, "truncation_stats.csv"))
    write_distribution_csvs(dists, args.output_dir)
    plot_distributions(dists, args.Lmax, args.Nmax, args.Omax, args.K, args.output_dir)
    print_report(stats)
    print(f"\n  Results saved to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
