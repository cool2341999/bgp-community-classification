"""
temporal_anomaly.py — Temporal anomaly detection in BGP community usage.

Detects anomalous shifts in per-AS and per-country community category
distributions over time.  Input: a single prediction file (community→class
mapping), an AS-to-country mapping file, and a directory of daily detail
CSVs (MMDD_detail.csv in train.csv format).

Flags:
  - Sudden community volume spikes/drops (silent AS → active, or vice versa)
  - Abrupt action-ratio shifts (potential routing policy or security events)
  - Country-level mass shifts in community usage patterns

Usage:
  python analysis/temporal_anomaly.py \
      --predictions /path/to/predictions.csv \
      --as_country_path /path/to/as_country.txt \
      --data_dir /path/to/daily_detail_files/ \
      --output_dir ./anomaly_results \
      --focus_country US
"""

import sys, os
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
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


warnings.filterwarnings("ignore")

# ── Academic plotting style ──
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'STIXGeneral']
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['font.size'] = 12
plt.rcParams['mathtext.fontset'] = 'stix'


plt.style.use('default')  # base style; avoids seaborn font conflicts
plt.rcParams['axes.grid'] = False
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['figure.facecolor'] = 'white'


plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['xtick.labelcolor'] = 'black'
plt.rcParams['ytick.labelcolor'] = 'black'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['legend.edgecolor'] = 'black'

plt.rcParams['axes.linewidth'] = 1.5
plt.rcParams['lines.linewidth'] = 2.0
plt.rcParams['lines.markersize'] = 8

sns.set_palette("husl")  


# ====================================================================
# Data loading
# ====================================================================

def load_predictions_map(path: str) -> dict:
    """Load prediction CSV and build community→class lookup.

    Returns dict: community_string → predicted_class (e.g. 'action' / 'info')
    """
    df = pd.read_csv(path)
    col_map = {}
    for c in df.columns:
        cs = c.strip().lower()
        if cs in ("comm", "community"):
            col_map[c] = "community"
        elif cs in ("predicted_class", "pred_class"):
            col_map[c] = "predicted_class"
        elif cs in ("predicted_label", "pred_label"):
            col_map[c] = "predicted_label"
    df = df.rename(columns=col_map)

    if "community" not in df.columns or "predicted_class" not in df.columns:
        raise KeyError("Prediction file must have 'community' and 'predicted_class' columns")

    df["community"] = df["community"].astype(str).str.strip()
    df["predicted_class"] = df["predicted_class"].astype(str).str.strip()
    class_map = dict(zip(df["community"], df["predicted_class"]))
    print(f"  Loaded prediction map: {len(class_map)} communities, "
          f"{df['predicted_class'].nunique()} classes")
    return class_map


def load_as_country_map(path: str) -> dict:
    """Load AS-to-country mapping file.  Format: ASN org_name, country_code"""
    country_map = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            try:
                asn = parts[0]
                int(parts[0])
            except ValueError:
                continue
            cc = parts[-1].upper()
            if len(cc) > 2 and "," in cc:
                cc = cc.split(",")[-1].strip()
            country_map[asn] = cc
    print(f"  Loaded country map: {len(country_map)} ASes")
    return country_map


def scan_daily_files(data_dir: str, pattern: str = r"^\d{4}_detail\.csv$") -> list:
    """Scan data_dir for daily detail CSV files sorted by filename (chronological).

    Returns list of (date_label, filepath) tuples, e.g. [('0501', '/path/0501_detail.csv'), ...]
    """
    files = []
    for fname in sorted(os.listdir(data_dir)):
        if re.match(pattern, fname):
            date_label = fname[:4]
            files.append((date_label, os.path.join(data_dir, fname)))
    print(f"  Scanned {len(files)} daily files from {data_dir}")
    return files


def extract_asn(community: str) -> str:
    """Extract AS prefix from community string, e.g. '174:2121' → '174'."""
    return community.split(":")[0]


def process_daily_file(filepath: str, class_map: dict) -> dict:
    """Read one daily detail CSV and compute per-AS daily statistics.

    The detail CSV has columns: community, on_path_set, off_path_set
    (same format as train.csv / test.csv).

    Returns dict: asn → {"total": N, "action": N, "info": N, "unclassified": N,
                         "communities": set}
    """
    df = pd.read_csv(filepath)
    if "community" not in df.columns:
        raise KeyError(f"Missing 'community' column in {filepath}. Columns: {list(df.columns)}")

    as_stats = defaultdict(lambda: {"total": 0, "action": 0, "info": 0,
                                     "unclassified": 0, "communities": set()})

    for _, row in df.iterrows():
        comm = str(row["community"]).strip()
        asn = extract_asn(comm)
        cls = class_map.get(comm, "unclassified")

        stats = as_stats[asn]
        stats["total"] += 1
        stats["communities"].add(comm)
        if cls == "unclassified":
            stats["unclassified"] += 1
        elif cls.lower() in ("action",):
            stats["action"] += 1
        else:
            stats["info"] += 1

    # Convert to plain dict
    return {asn: dict(s) for asn, s in as_stats.items()}


# ====================================================================
# Time series construction
# ====================================================================

def build_time_series(daily_stats: list, dates: list,
                      country_map: dict = None) -> pd.DataFrame:
    """Build AS × day time series DataFrame from per-day statistics.

    Parameters
    ----------
    daily_stats : list of dict[asn → daily_counts]
    dates : list of date_label strings (e.g. ['0501', '0502', ...])
    country_map : optional dict[asn → country_code]

    Returns
    -------
    DataFrame with columns: asn, date, total_comm, action_count, info_count,
    unclassified_count, action_ratio, unique_communities, country_code
    """
    rows = []
    for date_label, day_dict in zip(dates, daily_stats):
        for asn, s in day_dict.items():
            total = s["total"]
            action_r = s["action"] / total if total > 0 else 0.0
            rows.append({
                "asn": asn,
                "date": date_label,
                "total_comm": total,
                "action_count": s["action"],
                "info_count": s["info"],
                "unclassified_count": s["unclassified"],
                "action_ratio": round(action_r, 6),
                "unique_communities": len(s["communities"]),
            })
    ts = pd.DataFrame(rows)
    if len(ts) == 0:
        print("  WARNING: No data in time series.")
        return ts
    # Derive numerical day index for window operations
    date_order = {d: i for i, d in enumerate(dates)}
    ts["day_idx"] = ts["date"].map(date_order)
    ts["asn_int"] = pd.to_numeric(ts["asn"], errors="coerce")
    if country_map:
        ts["country_code"] = ts["asn"].map(country_map).fillna("ZZ")
    print(f"  Time series built: {len(ts)} rows, {ts['asn'].nunique()} ASes, "
          f"{ts['date'].nunique()} days")
    return ts


# ====================================================================
# Anomaly detection
# ====================================================================

def compute_rolling_stats(ts: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Compute per-AS rolling mean/std for action_ratio and total_comm.

    Uses a short window (default 3) suitable for limited-duration observations.
    """
    ts = ts.sort_values(["asn", "day_idx"]).reset_index(drop=True)
    ts["action_roll_mean"] = ts.groupby("asn")["action_ratio"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=2).mean()
    )
    ts["action_roll_std"] = ts.groupby("asn")["action_ratio"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=2).std()
    )
    ts["total_roll_mean"] = ts.groupby("asn")["total_comm"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=2).mean()
    )
    ts["total_roll_std"] = ts.groupby("asn")["total_comm"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=2).std()
    )
    return ts


def detect_as_anomalies(ts: pd.DataFrame, z_thresh: float = 2.0,
                        vol_mult: float = 2.5, min_total: int = 5) -> pd.DataFrame:
    """Detect per-AS anomalies in the time series.

    Anomaly types:
      - action_spike:   action_ratio_z > +z_thresh
      - action_drop:    action_ratio_z < -z_thresh
      - volume_spike:   total_comm > roll_mean + 3*roll_std
      - volume_drop:    total_comm < roll_mean - 3*roll_std (and roll_mean > 0)
      - silent_to_active:  total_comm jumps from <=2 to >=min_total
      - active_to_silent:  total_comm drops from >=min_total to <=2

    Returns DataFrame of detected anomalies.
    """
    ts = compute_rolling_stats(ts)

    # Build a quick lookup: (asn, day_idx) → total_comm
    ts_index = ts.set_index(["asn", "day_idx"])["total_comm"]

    min_day_idx = ts["day_idx"].min()
    anomalies = []
    for asn, grp in ts.groupby("asn"):
        grp = grp.sort_values("day_idx").reset_index(drop=True)
        first_observed_day = grp["day_idx"].min()
        prev_total = 0
        for _, row in grp.iterrows():
            total = row["total_comm"]
            a_ratio = row["action_ratio"]
            a_rm = row["action_roll_mean"]
            a_rs = row["action_roll_std"]
            t_rm = row["total_roll_mean"]
            t_rs = row["total_roll_std"]
            day = row["day_idx"]

            if pd.notna(a_rm) and pd.notna(a_rs) and a_rs > 0:
                z = (a_ratio - a_rm) / a_rs
                if z > z_thresh:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "action_spike",
                                      "action_ratio": a_ratio,
                                      "z_score": round(z, 3),
                                      "total_comm": total})
                elif z < -z_thresh:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "action_drop",
                                      "action_ratio": a_ratio,
                                      "z_score": round(z, 3),
                                      "total_comm": total})

            if pd.notna(t_rm) and pd.notna(t_rs) and t_rs > 0:
                if total > t_rm + vol_mult * t_rs and total >= min_total:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "volume_spike",
                                      "total_comm": total,
                                      "roll_mean": round(t_rm, 1),
                                      "action_ratio": a_ratio})
                elif total < t_rm - vol_mult * t_rs and t_rm >= min_total:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "volume_drop",
                                      "total_comm": total,
                                      "roll_mean": round(t_rm, 1),
                                      "action_ratio": a_ratio})

            # Silent-to-active / active-to-silent transitions
            if day > first_observed_day:
                # AS was observed before; check for sudden change
                prev = prev_total if prev_total > 0 else ts_index.get((asn, day - 1), 0)
                if prev <= 2 and total >= min_total:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "silent_to_active",
                                      "total_comm": total,
                                      "prev_total": prev,
                                      "action_ratio": a_ratio})
                elif prev >= min_total and total <= 2:
                    anomalies.append({"asn": asn, "date": row["date"],
                                      "type": "active_to_silent",
                                      "total_comm": total,
                                      "prev_total": prev,
                                      "action_ratio": a_ratio})
            elif day == first_observed_day and day > min_day_idx and total >= min_total:
                # AS appeared mid-period — not on the very first day
                anomalies.append({"asn": asn, "date": row["date"],
                                  "type": "newly_active",
                                  "total_comm": total,
                                  "action_ratio": a_ratio})
            prev_total = total

    result = pd.DataFrame(anomalies)
    if len(result) > 0:
        result = result.sort_values(["date", "asn"]).reset_index(drop=True)
    print(f"  AS-level anomalies detected: {len(result)}")
    return result


def build_country_time_series(ts: pd.DataFrame, country_map: dict) -> pd.DataFrame:
    """Aggregate per-AS time series to per-country level."""
    ts = ts.copy()
    ts["country_code"] = ts["asn"].map(country_map).fillna("ZZ")
    country_ts = ts.groupby(["country_code", "date", "day_idx"], as_index=False).agg(
        total_comm=("total_comm", "sum"),
        action_count=("action_count", "sum"),
        info_count=("info_count", "sum"),
        n_as=("asn", "nunique"),
    )
    country_ts["action_ratio"] = np.where(
        country_ts["total_comm"] > 0,
        country_ts["action_count"] / country_ts["total_comm"], 0.0
    ).round(6)
    return country_ts.sort_values(["country_code", "day_idx"])


def detect_country_anomalies(ct: pd.DataFrame, z_thresh: float = 1.8,
                              min_total: int = 20) -> pd.DataFrame:
    """Detect country-level anomalies using rolling z-score on action_ratio.

    Same anomaly types as AS-level but with country-appropriate thresholds.
    """
    ct = ct.sort_values(["country_code", "day_idx"]).reset_index(drop=True)
    ct["action_roll_mean"] = ct.groupby("country_code")["action_ratio"].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean()
    )
    ct["action_roll_std"] = ct.groupby("country_code")["action_ratio"].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).std()
    )
    ct["total_roll_mean"] = ct.groupby("country_code")["total_comm"].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).mean()
    )
    ct["total_roll_std"] = ct.groupby("country_code")["total_comm"].transform(
        lambda x: x.shift(1).rolling(7, min_periods=3).std()
    )

    anomalies = []
    for cc, grp in ct.groupby("country_code"):
        grp = grp.sort_values("day_idx")
        for _, row in grp.iterrows():
            if pd.notna(row["action_roll_mean"]) and pd.notna(row["action_roll_std"]) and row["action_roll_std"] > 0:
                z = (row["action_ratio"] - row["action_roll_mean"]) / row["action_roll_std"]
                if z > z_thresh:
                    anomalies.append({"country_code": cc, "date": row["date"],
                                      "type": "country_action_spike",
                                      "action_ratio": row["action_ratio"],
                                      "z_score": round(z, 3),
                                      "n_as": int(row["n_as"])})
                elif z < -z_thresh:
                    anomalies.append({"country_code": cc, "date": row["date"],
                                      "type": "country_action_drop",
                                      "action_ratio": row["action_ratio"],
                                      "z_score": round(z, 3),
                                      "n_as": int(row["n_as"])})

            if (pd.notna(row["total_roll_mean"]) and pd.notna(row["total_roll_std"])
                    and row["total_roll_std"] > 0):
                if row["total_comm"] > row["total_roll_mean"] + 3 * row["total_roll_std"]:
                    anomalies.append({"country_code": cc, "date": row["date"],
                                      "type": "country_volume_spike",
                                      "total_comm": int(row["total_comm"]),
                                      "n_as": int(row["n_as"])})

    result = pd.DataFrame(anomalies)
    if len(result) > 0:
        result = result.sort_values(["date", "country_code"]).reset_index(drop=True)
    print(f"  Country-level anomalies detected: {len(result)}")
    return result


# ====================================================================
# Plotting
# ====================================================================

# Anomaly-type → colour mapping (for consistent legends)
_ANOMALY_COLORS = {
    "volume_spike":       "#e41a1c",
    "country_volume_spike": "#e41a1c",
    "volume_drop":        "#8b0000",
    "action_spike":       "#4daf4a",
    "country_action_spike": "#4daf4a",
    "action_drop":        "#ff7f00",
    "country_action_drop": "#ff7f00",
    "silent_to_active":   "#377eb8",
    "active_to_silent":   "#984ea3",
    "newly_active":       "#00ced1",
}


def _short_type(t: str) -> str:
    """Compact anomaly type label for legends."""
    return t.replace("country_", "").replace("_", " ")


def _annotate_anomalies(ax, dates, anomalies_subset, collect_legend: dict = None):
    """Draw colour-coded vertical lines for anomaly events on an axis.

    Parameters
    ----------
    collect_legend : dict or None
        If a dict is passed, entries ``{short_label: colour}`` are accumulated
        here so the caller can build a unified legend afterwards.
    """
    if len(anomalies_subset) == 0:
        return
    for _, arow in anomalies_subset.iterrows():
        if arow["date"] not in dates:
            continue
        idx = dates.index(arow["date"])
        atype = str(arow["type"])
        color = _ANOMALY_COLORS.get(atype, "gray")
        ax.axvline(idx, color=color, alpha=0.45, lw=1.8, zorder=0)
        if collect_legend is not None:
            collect_legend[_short_type(atype)] = color


def _select_top_by_anomaly_type(anomalies: pd.DataFrame, id_col: str,
                                 top_per_type: int = 2, max_total: int = 12) -> list:
    """Select the most significant entities per anomaly type.

    For each anomaly type, picks the top_per_type entities with the largest
    absolute z_score (or count if z_score unavailable), then returns a unified
    list capped at max_total.
    """
    if len(anomalies) == 0:
        return []
    selected = []
    for atype, grp in anomalies.groupby("type"):
        grp = grp.copy()
        if "z_score" in grp.columns:
            grp["_rank"] = grp["z_score"].abs()
        else:
            grp["_rank"] = grp.groupby(id_col)[id_col].transform("count")
        top = grp.sort_values("_rank", ascending=False)[id_col].unique()[:top_per_type]
        selected.extend(top)
    # Deduplicate preserving order
    seen = set()
    result = []
    for x in selected:
        if x not in seen:
            result.append(x)
            seen.add(x)
    return result[:max_total]


def _auto_ylim(values, pad_ratio: float = 0.15):
    """Return (ymin, ymax) that tightly frames *values* with padding.

    When a ratio is flat (e.g. always ~0.5), a full 0–1 axis hides variation.
    The padding is proportional to the data range, with an absolute floor of
    0.05 so perfectly constant lines still have visual breathing room.
    """
    v = np.asarray(values)
    lo, hi = float(v.min()), float(v.max())
    span = max(hi - lo, 0.01)  # avoid division by zero
    pad = max(span * pad_ratio, 0.05)
    return max(0, lo - pad), min(1, hi + pad)


def _format_dates(dates: list, year: str = "2026") -> list:
    """Convert MMDD strings like '0301' → '2026-03-01'."""
    return [f"{year}-{str(d)[:2]}-{str(d)[2:]}" if len(str(d)) == 4 else str(d)
            for d in dates]


def _add_subplot_legend(ax, subset_entries: dict):
    """Add a compact horizontal legend inside the subplot."""
    if not subset_entries:
        return
    items = sorted(subset_entries.items())
    n = len(items)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    handles = [plt.Line2D([0], [0], color=c, lw=1.5, label=l) for l, c in items]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=7, ncol=cols,
                    framealpha=0.75, handlelength=1.5, labelspacing=0.25,
                    columnspacing=0.6, borderpad=0.25)
    leg.get_frame().set_linewidth(0.3)


def plot_top_as_timeseries(ts: pd.DataFrame, anomalies: pd.DataFrame,
                           output_dir: str = ""):
    """Daily action ratio + volume for top ASes by anomaly significance."""
    if len(ts) == 0:
        return
    if len(anomalies) > 0:
        top_list = _select_top_by_anomaly_type(anomalies, "asn", top_per_type=2, max_total=12)
    else:
        top_list = ts.groupby("asn")["total_comm"].sum().nlargest(10).index.tolist()
    top_list = [str(a) for a in top_list]

    cols = 2
    rows = (len(top_list) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.8 * rows), squeeze=False)
    axes = axes.flatten()

    legend_entries = {}

    for i, asn in enumerate(top_list):
        ax = axes[i]
        as_ts = ts[ts["asn"] == asn].sort_values("day_idx")
        dates_raw = as_ts["date"].tolist()
        dates_fmt = _format_dates(dates_raw)
        x = range(len(dates_raw))
        ax.plot(x, as_ts["action_ratio"].values, "b-o", ms=4, lw=1.2)
        ax2 = ax.twinx()
        ax2.bar(x, as_ts["total_comm"].values, alpha=0.2, color="gray")
        ax2.set_ylabel("Total", fontsize=7)

        sub_anom = anomalies[anomalies["asn"] == asn] if len(anomalies) > 0 else pd.DataFrame()
        sub_legend = {}
        if len(sub_anom) > 0:
            _annotate_anomalies(ax, dates_raw, sub_anom, collect_legend=sub_legend)
            _annotate_anomalies(ax, dates_raw, sub_anom, collect_legend=legend_entries)

        _add_subplot_legend(ax, sub_legend)

        step = max(1, len(dates_fmt) // 6)
        ax.set_xticks(range(0, len(dates_fmt), step))
        ax.set_xticklabels([dates_fmt[j] for j in range(0, len(dates_fmt), step)],
                           fontsize=9, rotation=30)
        cc = ""
        if "country_code" in ts.columns:
            cc_vals = as_ts["country_code"].dropna().unique()
            cc = f" ({cc_vals[0]})" if len(cc_vals) > 0 else ""
        ax.set_title(f"AS{asn}{cc}", fontsize=9)
        ax.set_ylim(*_auto_ylim(as_ts["action_ratio"].values))

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    if legend_entries:
        handles = [plt.Line2D([0], [0], color=c, lw=2.5, label=l)
                   for l, c in sorted(legend_entries.items())]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)),
                   fontsize=9, framealpha=0.85, handlelength=1.5)

    fig.suptitle("Top AS Daily Action Ratio & Community Volume", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"top_as_timeseries.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved top_as_timeseries.{{pdf,png}} ({len(top_list)} ASes)")


def plot_top_country_timeseries(country_ts: pd.DataFrame, country_anomalies: pd.DataFrame,
                                output_dir: str = ""):
    """Daily action ratio for top countries by anomaly significance."""
    if len(country_ts) == 0:
        return
    if len(country_anomalies) > 0:
        top_cc = _select_top_by_anomaly_type(country_anomalies, "country_code",
                                              top_per_type=2, max_total=12)
    else:
        top_cc = country_ts.groupby("country_code")["total_comm"].sum().nlargest(10).index.tolist()

    cols = 2
    rows = (len(top_cc) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.8 * rows), squeeze=False)
    axes = axes.flatten()

    legend_entries = {}

    for i, cc in enumerate(top_cc):
        ax = axes[i]
        cc_ts = country_ts[country_ts["country_code"] == cc].sort_values("day_idx")
        dates_raw = cc_ts["date"].tolist()
        dates_fmt = _format_dates(dates_raw)
        x = range(len(dates_raw))
        ax.plot(x, cc_ts["action_ratio"].values, "g-o", ms=4, lw=1.2)
        ax2 = ax.twinx()
        ax2.bar(x, cc_ts["total_comm"].values, alpha=0.2, color="gray")
        ax2.set_ylabel("Total", fontsize=7)

        sub_anom = country_anomalies[country_anomalies["country_code"] == cc] if len(country_anomalies) > 0 else pd.DataFrame()
        sub_legend = {}
        if len(sub_anom) > 0:
            _annotate_anomalies(ax, dates_raw, sub_anom, collect_legend=sub_legend)
            _annotate_anomalies(ax, dates_raw, sub_anom, collect_legend=legend_entries)

        _add_subplot_legend(ax, sub_legend)

        step = max(1, len(dates_fmt) // 6)
        ax.set_xticks(range(0, len(dates_fmt), step))
        ax.set_xticklabels([dates_fmt[j] for j in range(0, len(dates_fmt), step)],
                           fontsize=9, rotation=30)
        ax.set_title(f"{cc} (n_as={int(cc_ts['n_as'].iloc[0]) if 'n_as' in cc_ts.columns else '?'})",
                     fontsize=9)
        ax.set_ylim(*_auto_ylim(cc_ts["action_ratio"].values))

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    if legend_entries:
        handles = [plt.Line2D([0], [0], color=c, lw=2.5, label=l)
                   for l, c in sorted(legend_entries.items())]
        fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)),
                   fontsize=9, framealpha=0.85, handlelength=1.5)

    fig.suptitle("Top Country Daily Action Ratio & Community Volume", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.07, 1, 1])
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"top_country_timeseries.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved top_country_timeseries.{{pdf,png}} ({len(top_cc)} countries)")


def plot_country_anomaly_heatmap(country_anomalies: pd.DataFrame, output_dir: str):
    """Heatmap: anomaly count per country per anomaly type."""
    if len(country_anomalies) == 0:
        return
    pivot = country_anomalies.groupby(["country_code", "type"]).size().unstack(fill_value=0)
    if pivot.empty or pivot.sum().sum() == 0:
        return
    pivot["_total"] = pivot.sum(axis=1)
    pivot = pivot.nlargest(20, "_total").drop(columns="_total")
    if pivot.empty:
        return

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.5),
                                    max(4, len(pivot) * 0.4)))
    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
                linewidths=0.5, cbar_kws={"label": "Anomaly count"})
    ax.set_title("Country-Level Anomaly Summary")
    ax.set_xlabel("Anomaly Type")
    ax.set_ylabel("Country")
    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"country_anomaly_heatmap.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved country_anomaly_heatmap.{{pdf,png}}")


def plot_focus_country_stacked(ts: pd.DataFrame, as_anomalies: pd.DataFrame,
                               country_anomalies: pd.DataFrame,
                               country_ts: pd.DataFrame,
                               focus_cc: str, country_map: dict, output_dir: str):
    """Stacked area chart: top-10 ASes by anomaly count + others for a focus country."""
    cc_ases = {asn for asn, cc in country_map.items() if cc == focus_cc}
    if not cc_ases:
        print(f"  [SKIP] focus_stacked {focus_cc}: no ASes in country map")
        return
    cc_ts = ts[ts["asn"].isin(cc_ases)]
    if len(cc_ts) == 0:
        return

    # Identify top-10 ASes by ANOMALY count (fallback to community count)
    if len(as_anomalies) > 0:
        cc_anom_as = as_anomalies[as_anomalies["asn"].isin(cc_ases)]
        as_anom_count = cc_anom_as["asn"].value_counts()
        top10_as = as_anom_count.head(10).index.tolist()
    else:
        top10_as = []
    # Fill remaining slots with largest ASes by community count
    if len(top10_as) < 10:
        as_total = cc_ts.groupby("asn")["total_comm"].sum().sort_values(ascending=False)
        for a in as_total.index:
            if a not in top10_as:
                top10_as.append(a)
            if len(top10_as) >= 10:
                break
    other_as = [a for a in cc_ases if a not in top10_as]

    dates_sorted = sorted(cc_ts["date"].dropna().unique())
    first_date = dates_sorted[0]

    def _build_series(as_list):
        subset = cc_ts[cc_ts["asn"].isin(as_list)]
        return subset.groupby("date")["total_comm"].sum()

    # Compute initial community count for sorting (bottom=largest, top=smallest)
    init_counts = {}
    for asn in top10_as:
        s = _build_series([asn])
        init_counts[str(asn)] = s.get(first_date, 0)
    if other_as:
        s_other = _build_series(other_as)
        init_counts["others"] = s_other.get(first_date, 0)

    # Sort: largest at bottom, smallest at top (dict insertion order = bottom→top)
    sorted_keys = sorted(init_counts, key=init_counts.get, reverse=True)
    # Always place "others" as the topmost layer (last in stacking order)
    if "others" in sorted_keys:
        sorted_keys.remove("others")
        sorted_keys.append("others")

    stacked = {}
    for key in sorted_keys:
        if key == "others":
            stacked[key] = _build_series(other_as).reindex(dates_sorted, fill_value=0).values
        else:
            stacked[key] = _build_series([key]).reindex(dates_sorted, fill_value=0).values

    cc_anom = country_anomalies[country_anomalies["country_code"] == focus_cc]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6),
                                   gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

    x = range(len(dates_sorted))
    # Paul Tol bright + muted qualitative palette (11 colours, colourblind-friendly)
    _stacked_colors = ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE',
                       '#AA3377', '#BBBBBB', '#332288', '#DDCC77', '#88CCEE', '#44AA99']
    colors = _stacked_colors[:len(stacked)]
    ax1.stackplot(x, *stacked.values(), labels=list(stacked.keys()),
                  colors=colors, alpha=0.85)
    ax1.legend(loc="upper right", fontsize=12, ncol=3, framealpha=0.85,
               columnspacing=0.6, handlelength=1.2,
               prop={'family': 'serif', 'weight': 'bold', 'size': 10})
    ax1.set_ylabel("#Community", fontsize=20, fontweight='bold', fontfamily='serif')
    ax1.set_ylim(0, 300)
    ax1.axhline(0, color='black', linewidth=1.2)
    ax1.tick_params(labelsize=15, direction='in')
    plt.setp(ax1.get_xticklabels(), fontweight='bold')
    plt.setp(ax1.get_yticklabels(), fontweight='bold')

    # Grid lines on ax1 (y-axis only)
    from matplotlib.ticker import MultipleLocator
    ax1.yaxis.set_minor_locator(MultipleLocator(25))
    ax1.set_axisbelow(True)
    ax1.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, alpha=0.5, color='gray')
    ax1.grid(True, which='minor', axis='y', linestyle='--', linewidth=0.2, alpha=0.3, color='gray')

    # Country anomaly markers on stacked chart (thicker, vivid, full-length)
    if len(cc_anom) > 0:
        for _, arow in cc_anom.iterrows():
            if arow["date"] in dates_sorted:
                idx = dates_sorted.index(arow["date"])
                color = _ANOMALY_COLORS.get(str(arow["type"]), "red")
                ax1.axvline(idx, color=color, alpha=0.85, lw=3.5, ls="-")

    # Bottom panel: country-level action ratio
    cc_country = country_ts[country_ts["country_code"] == focus_cc].set_index("date")
    daily_ar = cc_country["action_ratio"].reindex(dates_sorted).fillna(0)
    ax2.plot(x, daily_ar.values, "r-o", ms=7, lw=2.5)
    ax2.set_ylabel("Action Ratio", fontsize=20, fontweight='bold', fontfamily='serif')
    ax2.set_ylim(*_auto_ylim(daily_ar.values))
    ax2.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    ax2.tick_params(labelsize=15, direction='in')
    plt.setp(ax2.get_xticklabels(), fontweight='bold')
    plt.setp(ax2.get_yticklabels(), fontweight='bold')

    # Grid lines with 0.02 minor granularity on y-axis
    ax2.yaxis.set_minor_locator(MultipleLocator(0.02))
    ax2.set_axisbelow(True)
    ax2.grid(True, which='major', linestyle='-', linewidth=0.4, alpha=0.5, color='gray')
    ax2.grid(True, which='minor', linestyle='--', linewidth=0.2, alpha=0.3, color='gray')

    # Hide top/right spines (academic clean style)
    for ax in (ax1, ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    legend_entries = {}
    if len(cc_anom) > 0:
        _annotate_anomalies(ax2, dates_sorted, cc_anom, collect_legend=legend_entries)
    if legend_entries:
        handles = [plt.Line2D([0], [0], color=c, lw=2.5, label=l.capitalize())
                   for l, c in sorted(legend_entries.items())]
        ax2.legend(handles=handles, loc="lower right", fontsize=12,
                   framealpha=0.85, ncol=3, columnspacing=0.6,
                   prop={'family': 'serif', 'weight': 'bold', 'size': 10})

    dates_fmt = _format_dates(dates_sorted)
    # Strip year: "2026-03-01" → "03-01"
    dates_fmt = [d[-5:] if len(d) >= 10 else d for d in dates_fmt]
    xtick_step = max(1, len(dates_fmt) // 10)
    xticks = range(0, len(dates_fmt), xtick_step)
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([dates_fmt[j] for j in xticks], fontsize=15, fontweight='bold', rotation=30)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"focus_stacked_{focus_cc}.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved focus_stacked_{focus_cc}.{{pdf,png}} "
          f"({len(top10_as)} ASes by anomaly + others)")


def plot_focus_as(ts: pd.DataFrame, as_anomalies: pd.DataFrame,
                  focus_as: str, output_dir: str):
    """Detailed single-AS plot: stacked bar (action/info) + action ratio line.

    Dual-axis: bottom = stacked bar of daily action_count + info_count,
    top overlay = action ratio line with anomaly markers.
    """
    as_ts = ts[ts["asn"] == focus_as].sort_values("day_idx")
    if len(as_ts) == 0:
        print(f"  [SKIP] focus_as={focus_as}: AS not found in time series")
        return

    dates_raw = as_ts["date"].tolist()
    dates_fmt = _format_dates(dates_raw)
    # Strip year: "2026-03-01" → "03-01"
    dates_fmt = [d[-5:] if len(d) >= 10 else d for d in dates_fmt]
    x = range(len(dates_raw))

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Stacked bar: action (bottom) + info (top) — Paul Tol CB-friendly colours
    action_vals = as_ts["action_count"].values
    info_vals = as_ts["info_count"].values
    ax1.bar(x, action_vals, color="#4477AA", alpha=0.85, label="Action", width=0.7)
    ax1.bar(x, info_vals, color="#EE6677", alpha=0.85, label="Info",
            bottom=action_vals, width=0.7)
    ax1.set_ylabel("#Community", fontsize=20, fontweight='bold', fontfamily='serif')
    ax1.axhline(0, color='black', linewidth=1.2)
    ax1.tick_params(labelsize=15, direction='in')
    plt.setp(ax1.get_xticklabels(), fontweight='bold')
    plt.setp(ax1.get_yticklabels(), fontweight='bold')

    # Grid lines on ax1 (y-axis only)
    ax1.set_axisbelow(True)
    ax1.grid(True, which='major', axis='y', linestyle='-', linewidth=0.4, alpha=0.5, color='gray')
    ax1.grid(True, which='minor', axis='y', linestyle='--', linewidth=0.2, alpha=0.3, color='gray')

    # Anomaly markers — offset overlapping lines on same day
    if len(as_anomalies) > 0:
        sub = as_anomalies[as_anomalies["asn"] == focus_as]
        # Count anomalies per date for offset spreading
        date_total = {}
        for _, arow in sub.iterrows():
            if arow["date"] in dates_raw:
                idx = dates_raw.index(arow["date"])
                date_total[idx] = date_total.get(idx, 0) + 1
        # Draw with horizontal offset when multiple markers share a date
        date_drawn = {}
        for _, arow in sub.iterrows():
            if arow["date"] in dates_raw:
                idx = dates_raw.index(arow["date"])
                n = date_drawn.get(idx, 0)
                date_drawn[idx] = n + 1
                total = date_total[idx]
                offset = (n - (total - 1) / 2) * 0.3 if total > 1 else 0.0
                color = _ANOMALY_COLORS.get(str(arow["type"]), "red")
                ax1.axvline(idx + offset, color=color, alpha=0.85, lw=3.0, ls="-")
        # Anomaly legend — upper right (aligned with action/info legend)
        sub_legend = {}
        for _, arow in sub.iterrows():
            atype = str(arow["type"])
            sub_legend[_short_type(atype).capitalize()] = _ANOMALY_COLORS.get(atype, "gray")
        if sub_legend:
            handles = [plt.Line2D([0], [0], color=c, lw=2.5, label=l)
                       for l, c in sorted(sub_legend.items())]
            leg2 = ax1.legend(handles=handles, loc="center right",
                              bbox_to_anchor=(0.95, 0.65),
                              fontsize=10,
                              framealpha=0.9, ncol=1,
                              title="Anomalies", title_fontsize=12,
                              prop={'family': 'serif', 'weight': 'bold', 'size': 9})
            leg2.get_title().set_fontweight('bold')
            ax1.add_artist(leg2)

    # Action ratio overlay
    ax2 = ax1.twinx()
    ax2.plot(x, as_ts["action_ratio"].values, "ko-", ms=7, lw=2.5, label="Action ratio")
    ax2.set_ylabel("Action Ratio", fontsize=20, fontweight='bold', fontfamily='serif')
    ax2.set_ylim(*_auto_ylim(as_ts["action_ratio"].values))
    ax2.tick_params(labelsize=15, direction='in')
    plt.setp(ax2.get_xticklabels(), fontweight='bold')
    plt.setp(ax2.get_yticklabels(), fontweight='bold')

    # Bar + ratio legend — below Anomalies legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    bar_lines = [h for h, l in zip(lines1, labels1) if l in ("Action", "Info")]
    bar_labels = [l for l in labels1 if l in ("Action", "Info")]
    ax1.legend(bar_lines + lines2, [l.capitalize() for l in bar_labels + labels2],
               loc="center right", bbox_to_anchor=(0.945, 0.45),
               fontsize=10, framealpha=0.85, ncol=1,
               prop={'family': 'serif', 'weight': 'bold', 'size': 9})

    # Hide top/right spines (academic clean style)
    for ax in (ax1, ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    step = max(1, len(dates_fmt) // 10)
    xticks = range(0, len(dates_fmt), step)
    ax1.set_xticks(xticks)
    ax1.set_xticklabels([dates_fmt[j] for j in xticks], fontsize=15, fontweight='bold', rotation=30)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"focus_as_{focus_as}.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved focus_as_{focus_as}.{{pdf,png}}")


# ====================================================================
# Report
# ====================================================================

def _anomaly_concentration(anomalies: pd.DataFrame, id_col: str,
                           n_total: int) -> dict:
    """Compute anomaly concentration statistics.

    Returns dict with: n_unique_anomalous, pct_of_total, mean_per_id,
    median_per_id, max_per_id, and cumulative shares for top-5%, 10%, 20%, 50%.
    """
    if len(anomalies) == 0:
        return {"n_unique_anomalous": 0, "pct_of_total": 0.0}
    per_id = anomalies[id_col].value_counts()
    n_unique = len(per_id)
    total_records = len(anomalies)

    stats_dict = {
        "n_total_ids": n_total,
        "n_total_records": total_records,
        "n_unique_anomalous": n_unique,
        "pct_of_total": round(100.0 * n_unique / max(n_total, 1), 1),
        "mean_anomalies_per_id": round(float(per_id.mean()), 1),
        "median_anomalies_per_id": round(float(per_id.median()), 1),
        "max_anomalies_per_id": int(per_id.max()),
    }

    # Cumulative share at top percentiles
    sorted_counts = per_id.sort_values(ascending=False)
    cumsum = sorted_counts.cumsum()
    for pct_label, top_n in [("top_5pct", max(1, int(0.05 * n_unique))),
                              ("top_10pct", max(1, int(0.10 * n_unique))),
                              ("top_20pct", max(1, int(0.20 * n_unique))),
                              ("top_50pct", max(1, int(0.50 * n_unique)))]:
        share = float(cumsum.iloc[min(top_n, len(cumsum)) - 1] / total_records)
        stats_dict[f"{pct_label}_share"] = round(share, 3)
        stats_dict[f"{pct_label}_n"] = min(top_n, len(cumsum))

    return stats_dict


def print_anomaly_report(ts: pd.DataFrame, anomalies: pd.DataFrame,
                         country_anomalies: pd.DataFrame, country_ts: pd.DataFrame,
                         top_n: int = 10):
    """Print summary of detected anomalies with concentration statistics."""
    print("\n" + "=" * 60)
    print("  TEMPORAL ANOMALY REPORT")
    print("=" * 60)

    # AS-level
    if len(anomalies) > 0:
        n_as_total = ts["asn"].nunique() if len(ts) > 0 else 0
        conc = _anomaly_concentration(anomalies, "asn", n_as_total)

        print(f"\n  AS-Level Summary:")
        print(f"    Total ASes observed:        {conc['n_total_ids']}")
        print(f"    Total anomaly records:      {conc['n_total_records']}")
        print(f"    Unique ASes with anomalies: {conc['n_unique_anomalous']}"
              f" ({conc['pct_of_total']}% of all ASes)")
        print(f"    Anomalies per AS — mean: {conc['mean_anomalies_per_id']}, "
              f"median: {conc['median_anomalies_per_id']}, max: {conc['max_anomalies_per_id']}")

        print(f"\n    Anomaly concentration (cumulative share of all records):")
        for pct in ["top_5pct", "top_10pct", "top_20pct", "top_50pct"]:
            label = pct.replace("_", " ")
            print(f"      {label} ({conc[f'{pct}_n']} ASes): "
                  f"{conc[f'{pct}_share']*100:.1f}% of all anomalies")

        type_counts = anomalies["type"].value_counts()
        print(f"\n    By type:")
        for t, c in type_counts.items():
            print(f"      {t}: {c}")

        print(f"\n    Top {top_n} AS by anomaly count:")
        top_as = anomalies["asn"].value_counts().head(top_n)
        for asn, cnt in top_as.items():
            types = anomalies[anomalies["asn"] == asn]["type"].value_counts()
            type_str = ", ".join(f"{t}:{c}" for t, c in types.items())
            print(f"      AS{str(asn):>8s}: {cnt} anomalies ({type_str})")
    else:
        print("\n  No AS-level anomalies detected.")

    # Country-level
    if len(country_anomalies) > 0:
        n_cc_total = country_ts["country_code"].nunique() if len(country_ts) > 0 else 0
        c_conc = _anomaly_concentration(country_anomalies, "country_code", n_cc_total)

        print(f"\n  Country-Level Summary:")
        print(f"    Total countries observed:        {c_conc['n_total_ids']}")
        print(f"    Total country anomaly records:   {c_conc['n_total_records']}")
        print(f"    Unique countries with anomalies: {c_conc['n_unique_anomalous']}"
              f" ({c_conc['pct_of_total']}% of all countries)")

        ctype_counts = country_anomalies["type"].value_counts()
        print(f"\n    By type:")
        for t, c in ctype_counts.items():
            print(f"      {t}: {c}")

        print(f"\n    Top {top_n} Countries by anomaly count:")
        top_cc = country_anomalies["country_code"].value_counts().head(top_n)
        for cc, cnt in top_cc.items():
            types = country_anomalies[country_anomalies["country_code"] == cc]["type"].value_counts()
            type_str = ", ".join(f"{t}:{c}" for t, c in types.items())
            print(f"      {cc:>6s}: {cnt} anomalies ({type_str})")
    else:
        print("\n  No country-level anomalies detected.")

    print("\n" + "=" * 60)


# ====================================================================
# Main
# ====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Detect temporal anomalies in per-AS and per-country "
                    "BGP community usage patterns."
    )
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to model predictions CSV (community→class mapping)")
    parser.add_argument("--as_country_path", type=str, required=True,
                        help="Path to AS-to-country mapping file")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory containing MMDD_detail.csv daily files. "
                             "Defaults to Config.data_path.")
    parser.add_argument("--output_dir", type=str, default="./anomaly_results",
                        help="Output directory. Default: ./anomaly_results")
    parser.add_argument("--z_thresh", type=float, default=2.5,
                        help="Z-score threshold for anomaly flagging. Default: 2.5")
    parser.add_argument("--focus_country", type=str, default=None,
                        help="Optional country code for detailed single-country analysis")
    parser.add_argument("--focus_as", type=str, default=None,
                        help="Optional AS number for detailed single-AS analysis")
    parser.add_argument("--force", action="store_true",
                        help="Force recomputation even if cached results exist")
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    ts_csv = os.path.join(output_dir, "as_daily_time_series.csv")
    country_ts_csv = os.path.join(output_dir, "country_daily_time_series.csv")
    as_anom_csv = os.path.join(output_dir, "as_anomalies.csv")
    country_anom_csv = os.path.join(output_dir, "country_anomalies.csv")

    cache_hit = (not args.force and os.path.exists(ts_csv))

    # Determine data_dir
    data_dir = args.data_dir
    if data_dir is None:
        try:
            from core.config import Config
            cfg = Config()
            data_dir = cfg.data_path
        except Exception:
            pass
    if data_dir is None or not os.path.isdir(data_dir):
        print(f"  ERROR: data_dir not found. Specify --data_dir.")
        print(f"  Attempted: {data_dir}")
        return

    # -- Steps 1-2: always run (fast - just loading mappings and listing files) --
    print("=" * 60)
    print("[1] Loading mappings")
    print("=" * 60)
    class_map = load_predictions_map(args.predictions)
    detected_classes = sorted(set(class_map.values()) - {"unclassified"})
    print(f"  Detected classes: {detected_classes}")
    country_map = load_as_country_map(args.as_country_path)

    print("\n" + "=" * 60)
    print("[2] Scanning daily detail files")
    print("=" * 60)
    daily_files = scan_daily_files(data_dir)
    if not daily_files:
        print("  ERROR: No MMDD_detail.csv files found in data_dir.")
        return
    dates = [d[0] for d in daily_files]

    # -- Steps 3-4: can be cached --
    if cache_hit:
        print(f"\n  Cached time series found; loading from disk (use --force to recompute)")
        ts = pd.read_csv(ts_csv)
        # Ensure asn is str and date is zero-padded 4-char string
        ts["asn"] = ts["asn"].astype(str)
        ts["date"] = ts["date"].astype(str).str.zfill(4)
        if "country_code" not in ts.columns:
            ts["country_code"] = ts["asn"].map(country_map).fillna("ZZ")
        country_ts = build_country_time_series(ts, country_map)
        country_ts.to_csv(country_ts_csv, index=False)
        print(f"  Loaded {len(ts)} AS-day rows; country time series rebuilt")
    else:
        print("\n" + "=" * 60)
        print(f"[3] Processing {len(daily_files)} daily files")
        print("=" * 60)
        daily_stats = []
        for date_label, filepath in daily_files:
            stats = process_daily_file(filepath, class_map)
            daily_stats.append(stats)
            total_comm = sum(s["total"] for s in stats.values())
            n_as = len(stats)
            print(f"  {date_label}: {total_comm} communities across {n_as} ASes")

        print("\n" + "=" * 60)
        print("[4] Building time series")
        print("=" * 60)
        ts = build_time_series(daily_stats, dates, country_map)
        if len(ts) == 0:
            print("  ERROR: Empty time series. Check input files.")
            return
        ts.to_csv(ts_csv, index=False)
        print(f"  Saved as_daily_time_series.csv ({len(ts)} rows)")

        country_ts = build_country_time_series(ts, country_map)
        country_ts.to_csv(country_ts_csv, index=False)
        print(f"  Saved country_daily_time_series.csv ({len(country_ts)} rows)")

    # -- Step 5: anomaly detection (always run - fast once ts is loaded) --
    print("\n" + "=" * 60)
    print("[5] Detecting anomalies")
    print("=" * 60)
    as_anomalies = detect_as_anomalies(ts, z_thresh=args.z_thresh)
    if len(as_anomalies) > 0:
        as_anomalies.to_csv(as_anom_csv, index=False)
        print(f"  Saved as_anomalies.csv ({len(as_anomalies)} rows)")

    country_anomalies = detect_country_anomalies(country_ts)
    if len(country_anomalies) > 0:
        country_anomalies.to_csv(country_anom_csv, index=False)
        print(f"  Saved country_anomalies.csv ({len(country_anomalies)} rows)")

    # -- Step 6: plots and report (always run) --
    print("\n" + "=" * 60)
    print("[6] Generating plots and report")
    print("=" * 60)

    print_anomaly_report(ts, as_anomalies, country_anomalies, country_ts)

    plot_top_as_timeseries(ts, as_anomalies, output_dir=output_dir)
    plot_top_country_timeseries(country_ts, country_anomalies, output_dir=output_dir)
    plot_country_anomaly_heatmap(country_anomalies, output_dir)

    if args.focus_country:
        plot_focus_country_stacked(ts, as_anomalies, country_anomalies,
                                   country_ts, args.focus_country, country_map,
                                   output_dir)
    if args.focus_as:
        plot_focus_as(ts, as_anomalies, args.focus_as, output_dir)

    # Save summary JSON
    summary = {
        "predictions_path": os.path.abspath(args.predictions),
        "data_dir": os.path.abspath(data_dir),
        "n_daily_files": len(daily_files),
        "date_range": f"{dates[0]}-{dates[-1]}" if dates else "N/A",
        "n_as_total": int(ts["asn"].nunique()) if len(ts) > 0 else 0,
        "n_anomalies_as": len(as_anomalies),
        "n_anomalies_country": len(country_anomalies),
    }
    with open(os.path.join(output_dir, "anomaly_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved anomaly_summary.json")

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()
