"""
temporal_path_dependency.py — AS-PATH dependency analysis over time.

For a focus AS, tracks community-level changes across consecutive daily
snapshots and quantifies which external ASes appear in on-path and off-path
sets, revealing path-level dependencies and their temporal evolution.

Two dependency metrics (for both on-path and off-path):
  pooled_proportion  = sum(AS_count_i) / sum(total_paths_i)
      Weighted by path count per community.
  binary_proportion  = n_communities_with_AS / total_communities
      Equal weight per community (Boolean presence).

Six analysis stages:
  1. Community change tracking (new / disappeared / persistent)
  2. Per-community AS counts + sample AS-PATHs
  3. Per-AS aggregation (pooled + binary proportions)
  4. Day-over-day AS dependency change detection
  5. Disappeared-community dependency vs. surviving control group
  6. Full output and reporting

Usage:
  python analysis/temporal_path_dependency.py \
      --predictions /path/to/predictions.csv \
      --as_country_path /path/to/as_country.txt \
      --data_dir /path/to/daily_detail_files/ \
      --focus_as 174 \
      --output_dir ./path_analysis_results
"""

import sys, os
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import re, csv, json, argparse, warnings
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ====================================================================
# Utility
# ====================================================================

def extract_asn(community: str) -> str:
    return community.split(":")[0]


def parse_path_set(path_str) -> list:
    """Parse pipe-separated path set into list of ASN lists."""
    if pd.isna(path_str) or not str(path_str).strip():
        return []
    paths = []
    for segment in str(path_str).split("|"):
        segment = segment.strip()
        if not segment:
            continue
        nodes = segment.split()
        paths.append(nodes)
    return paths


def compute_as_counts_and_sample(paths: list, focus_as: str) -> tuple:
    """Count external AS appearances and save one sample path per AS.

    Returns (counter, samples) where:
      counter: asn -> count (max 1 per path)
      samples: asn -> "AS1 AS2 AS3 ..." path string (first occurrence)
    """
    n_paths = len(paths)
    if n_paths == 0:
        return {}, {}
    counter = defaultdict(int)
    samples = {}
    for path_nodes in paths:
        seen = set()
        for node in path_nodes:
            if node == focus_as:
                continue
            if node not in seen:
                counter[node] += 1
                seen.add(node)
                if node not in samples:
                    samples[node] = " ".join(path_nodes)
    return dict(counter), samples


# ====================================================================
# Data loading
# ====================================================================

def load_predictions_map(path: str) -> dict:
    df = pd.read_csv(path)
    col_map = {}
    for c in df.columns:
        cs = c.strip().lower()
        if cs in ("comm", "community"):
            col_map[c] = "community"
        elif cs in ("predicted_class", "pred_class"):
            col_map[c] = "predicted_class"
    df = df.rename(columns=col_map)
    df["community"] = df["community"].astype(str).str.strip()
    df["predicted_class"] = df["predicted_class"].astype(str).str.strip()
    return dict(zip(df["community"], df["predicted_class"]))


def load_as_country_map(path: str) -> dict:
    cmap = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split(" ")
            if len(parts) < 2: continue
            try:
                int(parts[0])
            except ValueError:
                continue
            cc = parts[-1].upper()
            if len(cc) > 2 and "," in cc:
                cc = cc.split(",")[-1].strip()
            cmap[parts[0]] = cc
    return cmap


def scan_daily_files(data_dir: str) -> list:
    files = []
    for fname in sorted(os.listdir(data_dir)):
        if re.match(r"^\d{4}_detail\.csv$", fname):
            files.append((fname[:4], os.path.join(data_dir, fname)))
    print(f"  Scanned {len(files)} daily files from {data_dir}")
    return files


# ====================================================================
# Core processing — per-community
# ====================================================================

def process_community_row(row, focus_as: str, class_map: dict) -> dict:
    """Extract on-path and off-path AS counts + sample paths.

    Returns: {community, asn, predicted_class, on_n_paths, off_n_paths,
              on_counts: {asn: count}, off_counts: {asn: count},
              on_samples: {asn: path_str}, off_samples: {asn: path_str}}
    """
    comm = str(row["community"]).strip()
    on_paths = parse_path_set(row.get("on_path_set", ""))
    off_paths = parse_path_set(row.get("off_path_set", ""))
    on_counts, on_samples = compute_as_counts_and_sample(on_paths, focus_as)
    off_counts, off_samples = compute_as_counts_and_sample(off_paths, focus_as)
    return {
        "community": comm,
        "asn": extract_asn(comm),
        "predicted_class": class_map.get(comm, "unclassified"),
        "on_n_paths": len(on_paths),
        "off_n_paths": len(off_paths),
        "on_counts": on_counts,
        "off_counts": off_counts,
        "on_samples": on_samples,
        "off_samples": off_samples,
    }


def process_daily_file_for_as(filepath: str, focus_as: str,
                               class_map: dict) -> dict:
    df = pd.read_csv(filepath)
    df = df[df["community"].astype(str).str.startswith(f"{focus_as}:")]
    results = {}
    for _, row in df.iterrows():
        info = process_community_row(row, focus_as, class_map)
        results[info["community"]] = info
    return results


def compare_community_sets(day_a: dict, day_b: dict):
    a_set = set(day_a.keys())
    b_set = set(day_b.keys())
    return {
        "new": b_set - a_set,
        "disappeared": a_set - b_set,
        "persistent": a_set & b_set,
    }


# ====================================================================
# Aggregation: pooled + binary proportions
# ====================================================================

def aggregate_as_dependencies(comm_info_dict: dict, focus_as: str) -> dict:
    """Aggregate per-AS path dependencies across a set of communities.

    Two metrics (on- and off-path separately):
      pooled_proportion = sum(count_i) / sum(all_total_paths_i)
          Weighted by path count; large-path communities dominate.
      binary_proportion = n_communities_with_AS / total_communities
          Each community weighted equally (Boolean presence).

    Also stores a sample AS-path for each external AS.

    Returns dict: asn -> {on_pooled_proportion, on_binary_proportion,
                          on_n_communities, on_total_count, on_sample_path,
                          off_*, total_communities, total_on_paths, total_off_paths}
    """
    total_communities = len(comm_info_dict)
    on_total_counts = defaultdict(int)
    on_n_comm = defaultdict(int)
    off_total_counts = defaultdict(int)
    off_n_comm = defaultdict(int)
    on_total_paths = 0
    off_total_paths = 0
    on_samples = {}
    off_samples = {}

    for comm_info in comm_info_dict.values():
        for asn, cnt in comm_info.get("on_counts", {}).items():
            on_total_counts[asn] += cnt
            on_n_comm[asn] += 1
            if asn not in on_samples:
                on_samples[asn] = comm_info.get("on_samples", {}).get(asn, "")
        on_total_paths += comm_info.get("on_n_paths", 0)
        for asn, cnt in comm_info.get("off_counts", {}).items():
            off_total_counts[asn] += cnt
            off_n_comm[asn] += 1
            if asn not in off_samples:
                off_samples[asn] = comm_info.get("off_samples", {}).get(asn, "")
        off_total_paths += comm_info.get("off_n_paths", 0)

    result = {}
    all_asns = set(on_total_counts.keys()) | set(off_total_counts.keys())
    for asn in all_asns:
        result[asn] = {
            "on_total_count": on_total_counts.get(asn, 0),
            "on_n_communities": on_n_comm.get(asn, 0),
            "on_pooled_proportion": round(
                on_total_counts.get(asn, 0) / max(on_total_paths, 1), 6),
            "on_binary_proportion": round(
                on_n_comm.get(asn, 0) / max(total_communities, 1), 6),
            "on_sample_path": on_samples.get(asn, ""),
            "off_total_count": off_total_counts.get(asn, 0),
            "off_n_communities": off_n_comm.get(asn, 0),
            "off_pooled_proportion": round(
                off_total_counts.get(asn, 0) / max(off_total_paths, 1), 6),
            "off_binary_proportion": round(
                off_n_comm.get(asn, 0) / max(total_communities, 1), 6),
            "off_sample_path": off_samples.get(asn, ""),
        }
    # Attach denominators for downstream reference
    meta = {
        "_total_communities": total_communities,
        "_total_on_paths": on_total_paths,
        "_total_off_paths": off_total_paths,
    }
    result.update({k: v for k, v in meta.items() if k not in result})
    return result


# ====================================================================
# Comparison functions
# ====================================================================

def compare_dependencies(agg_a: dict, agg_b: dict, threshold: float = 0.10):
    """Detect ASes whose path dependency changed significantly between two days.

    Compares both pooled and binary proportions for on- and off-path.

    Returns list of dicts sorted by max delta.
    """
    # Extract meta
    meta_keys = {"_total_communities", "_total_on_paths", "_total_off_paths"}
    asns_a = set(agg_a.keys()) - meta_keys
    asns_b = set(agg_b.keys()) - meta_keys
    all_asns = asns_a | asns_b

    changes = []
    for asn in all_asns:
        a = agg_a.get(asn, {})
        b = agg_b.get(asn, {})
        d_on_pooled = (b.get("on_pooled_proportion", 0) -
                       a.get("on_pooled_proportion", 0))
        d_off_pooled = (b.get("off_pooled_proportion", 0) -
                        a.get("off_pooled_proportion", 0))
        d_on_bin = (b.get("on_binary_proportion", 0) -
                    a.get("on_binary_proportion", 0))
        d_off_bin = (b.get("off_binary_proportion", 0) -
                      a.get("off_binary_proportion", 0))
        max_delta = max(abs(d_on_pooled), abs(d_off_pooled),
                        abs(d_on_bin), abs(d_off_bin))
        if max_delta > threshold:
            changes.append({
                "asn": asn,
                # On-path
                "prev_on_pooled": a.get("on_pooled_proportion", 0),
                "curr_on_pooled": b.get("on_pooled_proportion", 0),
                "delta_on_pooled": round(d_on_pooled, 6),
                "prev_on_binary": a.get("on_binary_proportion", 0),
                "curr_on_binary": b.get("on_binary_proportion", 0),
                "delta_on_binary": round(d_on_bin, 6),
                "prev_on_n": a.get("on_n_communities", 0),
                "curr_on_n": b.get("on_n_communities", 0),
                "prev_total_comms": agg_a.get("_total_communities", 0),
                "curr_total_comms": agg_b.get("_total_communities", 0),
                "on_sample_path": b.get("on_sample_path", ""),
                # Off-path
                "prev_off_pooled": a.get("off_pooled_proportion", 0),
                "curr_off_pooled": b.get("off_pooled_proportion", 0),
                "delta_off_pooled": round(d_off_pooled, 6),
                "prev_off_binary": a.get("off_binary_proportion", 0),
                "curr_off_binary": b.get("off_binary_proportion", 0),
                "delta_off_binary": round(d_off_bin, 6),
                "prev_off_n": a.get("off_n_communities", 0),
                "curr_off_n": b.get("off_n_communities", 0),
                "off_sample_path": b.get("off_sample_path", ""),
            })
    return sorted(changes, key=lambda x: max(
        abs(x["delta_on_pooled"]), abs(x["delta_off_pooled"]),
        abs(x["delta_on_binary"]), abs(x["delta_off_binary"])), reverse=True)


def disappeared_vs_survived_analysis(disappeared_communities: set,
                                    persistent_communities: set,
                                    day_data: dict, focus_as: str,
                                    top_n: int = 20):
    """Compare path dependencies: disappeared group vs. surviving group.

    Uses the day_before data (the day communities were last seen).
    Computes pooled + binary proportions per group and returns ASes
    with the largest dependency gaps.

    Positive gap = over-represented in disappeared group (potential cause).
    Negative gap = over-represented in surviving group (protective factor).
    """
    disappeared_data = {c: day_data[c] for c in disappeared_communities if c in day_data}
    survived_data = {c: day_data[c] for c in persistent_communities if c in day_data}

    dep_agg = aggregate_as_dependencies(disappeared_data, focus_as) if disappeared_data else {}
    surv_agg = aggregate_as_dependencies(survived_data, focus_as) if survived_data else {}

    meta_keys = {"_total_communities", "_total_on_paths", "_total_off_paths"}
    all_asns = (set(dep_agg.keys()) | set(surv_agg.keys())) - meta_keys

    comparisons = []
    for asn in all_asns:
        d = dep_agg.get(asn, {})
        s = surv_agg.get(asn, {})
        comparisons.append({
            "asn": asn,
            "disappeared_on_pooled": d.get("on_pooled_proportion", 0),
            "survived_on_pooled": s.get("on_pooled_proportion", 0),
            "on_pooled_gap": round(d.get("on_pooled_proportion", 0) -
                                   s.get("on_pooled_proportion", 0), 6),
            "disappeared_on_binary": d.get("on_binary_proportion", 0),
            "survived_on_binary": s.get("on_binary_proportion", 0),
            "on_binary_gap": round(d.get("on_binary_proportion", 0) -
                                   s.get("on_binary_proportion", 0), 6),
            "disappeared_on_n": d.get("on_n_communities", 0),
            "survived_on_n": s.get("on_n_communities", 0),
            "n_disappeared_comms": dep_agg.get("_total_communities", 0),
            "n_survived_comms": surv_agg.get("_total_communities", 0),
            "disappeared_off_pooled": d.get("off_pooled_proportion", 0),
            "survived_off_pooled": s.get("off_pooled_proportion", 0),
            "off_pooled_gap": round(d.get("off_pooled_proportion", 0) -
                                    s.get("off_pooled_proportion", 0), 6),
            "disappeared_off_binary": d.get("off_binary_proportion", 0),
            "survived_off_binary": s.get("off_binary_proportion", 0),
            "off_binary_gap": round(d.get("off_binary_proportion", 0) -
                                    s.get("off_binary_proportion", 0), 6),
            "on_sample_path": d.get("on_sample_path", ""),
            "off_sample_path": d.get("off_sample_path", ""),
        })
    return sorted(comparisons, key=lambda x: max(
        abs(x["on_pooled_gap"]), abs(x["off_pooled_gap"]),
        abs(x["on_binary_gap"]), abs(x["off_binary_gap"])), reverse=True)[:top_n]


# ====================================================================
# Output helpers
# ====================================================================

def save_dicts_csv(records: list, path: str):
    if not records:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


# ====================================================================
# Main
# ====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Temporal AS-PATH dependency analysis for BGP communities.")
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--as_country_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--focus_as", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./path_analysis_results")
    parser.add_argument("--change_threshold", type=float, default=0.10)
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    data_dir = args.data_dir
    if data_dir is None:
        try:
            from core.config import Config
            data_dir = Config().data_path
        except Exception:
            pass
    if not data_dir or not os.path.isdir(data_dir):
        print(f"ERROR: data_dir not found: {data_dir}")
        return

    focus_as = args.focus_as
    country_map = load_as_country_map(args.as_country_path)
    cc = country_map.get(focus_as, "??")
    print(f"Focus AS: {focus_as} ({cc})")

    # [1] Load mappings
    print("=" * 60)
    print("[1] Loading mappings")
    print("=" * 60)
    class_map = load_predictions_map(args.predictions)
    print(f"  Prediction map: {len(class_map)} communities")

    # [2] Scan daily files
    print("\n" + "=" * 60)
    print("[2] Scanning daily files")
    print("=" * 60)
    daily_files = scan_daily_files(data_dir)
    if not daily_files:
        print("ERROR: No MMDD_detail.csv files found.")
        return

    # [3] Process each day
    print("\n" + "=" * 60)
    print(f"[3] Processing {len(daily_files)} daily files for AS{focus_as}")
    print("=" * 60)
    daily_data = {}
    daily_agg = {}
    daily_community_list = {}
    dates = [d[0] for d in daily_files]

    for date_label, filepath in daily_files:
        day_info = process_daily_file_for_as(filepath, focus_as, class_map)
        daily_data[date_label] = day_info
        daily_community_list[date_label] = sorted(day_info.keys())
        daily_agg[date_label] = aggregate_as_dependencies(day_info, focus_as)
        n_on = sum(1 for v in day_info.values() if v["on_n_paths"] > 0)
        n_off = sum(1 for v in day_info.values() if v["off_n_paths"] > 0)
        print(f"  {date_label}: {len(day_info)} communities (on:{n_on} off:{n_off})")

    for dl, comms in daily_community_list.items():
        with open(os.path.join(output_dir, f"communities_{dl}.csv"), "w") as f:
            f.write("community\n" + "\n".join(comms))

    # [4] Community change tracking + dependency changes
    print("\n" + "=" * 60)
    print("[4] Community change tracking (consecutive day pairs)")
    print("=" * 60)
    all_changes = []
    all_dep_changes = []

    for i in range(len(dates) - 1):
        d_prev, d_curr = dates[i], dates[i + 1]
        diff = compare_community_sets(daily_data[d_prev], daily_data[d_curr])
        print(f"  {d_prev} -> {d_curr}: "
              f"new={len(diff['new'])} disappeared={len(diff['disappeared'])} "
              f"persistent={len(diff['persistent'])}")

        for cat, cset in [("new", diff["new"]), ("disappeared", diff["disappeared"]),
                           ("persistent", diff["persistent"])]:
            for comm in sorted(cset):
                info = daily_data[d_curr].get(comm) or daily_data[d_prev].get(comm)
                if info:
                    all_changes.append({
                        "date_prev": d_prev, "date_curr": d_curr,
                        "change_type": cat, "community": comm,
                        "predicted_class": info["predicted_class"],
                        "on_n_paths": info["on_n_paths"],
                        "off_n_paths": info["off_n_paths"],
                    })

        dep_changes = compare_dependencies(daily_agg[d_prev], daily_agg[d_curr],
                                           threshold=args.change_threshold)
        for dc in dep_changes:
            dc["date_prev"] = d_prev
            dc["date_curr"] = d_curr
            all_dep_changes.append(dc)
        if dep_changes:
            print(f"    Dependency changes: {len(dep_changes)} ASes flagged")

    if all_changes:
        save_dicts_csv(all_changes, os.path.join(output_dir, "community_changes.csv"))
        print(f"  Saved community_changes.csv ({len(all_changes)} records)")

    if all_dep_changes:
        save_dicts_csv(all_dep_changes, os.path.join(output_dir, "dependency_changes.csv"))
        print(f"  Saved dependency_changes.csv ({len(all_dep_changes)} records)")

    # [5] Disappeared vs. survived analysis
    print("\n" + "=" * 60)
    print("[5] Disappeared vs. surviving community dependency analysis")
    print("=" * 60)
    all_dvs = []

    for i in range(len(dates) - 1):
        d_prev, d_curr = dates[i], dates[i + 1]
        diff = compare_community_sets(daily_data[d_prev], daily_data[d_curr])
        if len(diff["disappeared"]) < 3:
            continue

        dvs = disappeared_vs_survived_analysis(
            diff["disappeared"], diff["persistent"],
            daily_data[d_prev], focus_as, top_n=30)
        for entry in dvs:
            entry["date_prev"] = d_prev
            entry["date_curr"] = d_curr
            all_dvs.append(entry)
        print(f"  {d_prev} -> {d_curr}: {len(dvs)} ASes flagged "
              f"(from {len(diff['disappeared'])} disappeared vs "
              f"{len(diff['persistent'])} surviving)")

    if all_dvs:
        save_dicts_csv(all_dvs, os.path.join(output_dir, "disappeared_vs_survived.csv"))
        print(f"  Saved disappeared_vs_survived.csv ({len(all_dvs)} records)")

    # [6] Save per-day aggregation
    print("\n" + "=" * 60)
    print("[6] Saving per-day per-AS path dependency aggregates")
    print("=" * 60)
    for dl, agg in daily_agg.items():
        meta_keys = {"_total_communities", "_total_on_paths", "_total_off_paths"}
        rows = []
        for asn, a in agg.items():
            if asn in meta_keys:
                continue
            rows.append({"asn": asn, **a})
        if rows:
            pd.DataFrame(rows).to_csv(
                os.path.join(output_dir, f"as_dependencies_{dl}.csv"), index=False)
    print(f"  Saved as_dependencies_{{date}}.csv ({len(dates)} files)")

    # Per-day per-community raw counts + sample paths
    per_comm_dir = os.path.join(output_dir, "per_community_as_counts")
    os.makedirs(per_comm_dir, exist_ok=True)
    for dl, day_info in daily_data.items():
        rows = []
        for comm, info in day_info.items():
            for asn, cnt in info.get("on_counts", {}).items():
                rows.append({
                    "community": comm, "path_type": "on", "asn": asn,
                    "count": cnt, "n_paths": info["on_n_paths"],
                    "sample_path": info.get("on_samples", {}).get(asn, ""),
                })
            for asn, cnt in info.get("off_counts", {}).items():
                rows.append({
                    "community": comm, "path_type": "off", "asn": asn,
                    "count": cnt, "n_paths": info["off_n_paths"],
                    "sample_path": info.get("off_samples", {}).get(asn, ""),
                })
        if rows:
            save_dicts_csv(rows, os.path.join(per_comm_dir, f"day_{dl}.csv"))
    print(f"  Saved per_community_as_counts/day_{{date}}.csv ({len(dates)} files)")

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()
