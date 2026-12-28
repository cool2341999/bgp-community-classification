"""
community_analysis.py — Per-AS community category distribution analysis.

Groups model predictions by AS prefix, joins with CAIDA AS rank data,
and produces academic-style visualisations showing the relationship between
AS rank and category distribution (e.g. action vs info ratio).

Usage:
  python analysis/community_analysis.py \
      --predictions /path/to/predictions.csv \
      --as_rank_path /path/to/asns.jsonl \
      --output_dir ./analysis_results \
      --min_communities 10
"""

import sys, os
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import json
import argparse
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import UnivariateSpline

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

# ── Rank bin definitions (upper bound inclusive) ──
RANK_BINS = [
    (1, 10,       "1–10"),
    (11, 100,     "11–100"),
    (101, 1000,   "101–1K"),
    (1001, 10000, "1K–10K"),
    (10001, None, ">10K"),
]


# ====================================================================
# Data loading
# ====================================================================

def load_predictions(path: str) -> pd.DataFrame:
    """Load model prediction CSV.

    Expected columns: community, predicted_label, predicted_class, prob_*

    Returns DataFrame with added column ``asn`` (the AS prefix extracted
    from the community string).
    """
    df = pd.read_csv(path)

    col_map = {}
    for c in df.columns:
        cs = c.strip().lower()
        if cs in ("comm", "community"):
            col_map[c] = "community"
        elif cs in ("predicted_label", "pred_label"):
            col_map[c] = "predicted_label"
        elif cs in ("predicted_class", "pred_class"):
            col_map[c] = "predicted_class"
    df = df.rename(columns=col_map)

    if "community" not in df.columns:
        raise KeyError(f"Prediction file must have a 'community' column. Found: {list(df.columns)}")
    if "predicted_class" not in df.columns:
        raise KeyError(f"Prediction file must have a 'predicted_class' column. Found: {list(df.columns)}")

    df["community"] = df["community"].astype(str).str.strip()
    df["predicted_class"] = df["predicted_class"].astype(str).str.strip()
    df["asn"] = df["community"].str.split(":").str[0]
    # Convert ASN to int where possible (some may be non-numeric); keep as str for merging
    df["asn_int"] = pd.to_numeric(df["asn"], errors="coerce")

    print(f"  Loaded predictions: {len(df)} rows, {df['asn'].nunique()} unique ASes")
    cat_counts = df["predicted_class"].value_counts()
    for cat, cnt in cat_counts.items():
        print(f"    {cat}: {cnt} ({100*cnt/len(df):.1f}%)")
    return df


def load_as_rank_raw(path: str) -> pd.DataFrame:
    """Load raw AS rank data from asns.jsonl (one JSON object per line).

    Returns DataFrame with columns:
        asn (int), rank (int), cone_asns (int), degree_provider (int),
        degree_customer (int), degree_peer (int), country, org_name
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            cone = d.get("cone", {}) or {}
            deg = d.get("asnDegree", {}) or {}
            records.append({
                "asn": int(d["asn"]),
                "rank": int(d.get("rank", 0)),
                "cone_asns": int(cone.get("numberAsns", 0)),
                "degree_provider": int(deg.get("provider", 0)),
                "degree_customer": int(deg.get("customer", 0)),
                "degree_peer": int(deg.get("peer", 0)),
                "country": str(d.get("country", "")),
                "org_name": str(d.get("org_name", "")),
            })

    df = pd.DataFrame(records)
    df = df.sort_values("rank")
    print(f"  Loaded AS rank data: {len(df)} ASes, rank range [{df['rank'].min()}, {df['rank'].max()}]")
    return df


# ====================================================================
# Core analysis
# ====================================================================

def build_as_stats(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Group predictions by AS prefix and compute per-category statistics.

    Returns DataFrame with one row per AS containing:
        asn, asn_int, total, {cat}_count, {cat}_ratio, dominant_class
    """
    categories = sorted(pred_df["predicted_class"].unique())
    print(f"  Detected categories: {categories}")

    groups = pred_df.groupby("asn")
    rows = []
    for asn, grp in groups:
        total = len(grp)
        row = {"asn": asn, "total": total}
        for cat in categories:
            cnt = int((grp["predicted_class"] == cat).sum())
            row[f"{cat}_count"] = cnt
            row[f"{cat}_ratio"] = round(cnt / total, 6)
        row["dominant_class"] = max(categories, key=lambda c: row[f"{c}_count"])
        row["dominant_ratio"] = row[f"{row['dominant_class']}_ratio"]
        # Entropy of category distribution (normalised to [0,1] for 2+ classes)
        ratios = [row[f"{c}_ratio"] for c in categories if row[f"{c}_ratio"] > 0]
        if len(ratios) > 1:
            row["entropy"] = round(float(stats.entropy(ratios)), 6)
            n_classes = len(categories)
            row["entropy_norm"] = round(row["entropy"] / np.log(n_classes), 6) if n_classes > 1 else 0.0
        else:
            row["entropy"] = 0.0
            row["entropy_norm"] = 0.0
        rows.append(row)

    df = pd.DataFrame(rows)
    df["asn_int"] = pd.to_numeric(df["asn"], errors="coerce")
    df = df.sort_values("total", ascending=False).reset_index(drop=True)
    print(f"  AS-level stats: {len(df)} unique ASes, "
          f"total communities {df['total'].sum()}")
    return df


def merge_with_rank(as_stats: pd.DataFrame, rank_df: pd.DataFrame) -> pd.DataFrame:
    """Join AS statistics with CAIDA rank data on ASN (integer match)."""
    merged = as_stats.merge(rank_df, left_on="asn_int", right_on="asn",
                            how="left", suffixes=("", "_rank"))
    matched = merged["rank"].notna().sum()
    print(f"  Merged: {matched}/{len(merged)} ASes matched with rank data "
          f"({100*matched/max(len(merged),1):.1f}%)")
    return merged


def load_as_country(path: str) -> pd.DataFrame:
    """Load AS-to-country mapping file.

    Format (one entry per line):
        ASN org_name, country_code
    e.g.
        0 -Reserved AS-, ZZ
        1 LVLT-1 - Level 3 Parent, LLC, US

    Parsing: first token = ASN, last token = country_code, rest = org_name.
    Returns DataFrame: asn (int), country_code (str), country_org (str)
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            try:
                asn = int(parts[0])
            except ValueError:
                continue
            country_code = parts[-1].strip().upper()
            # Ensure 2-letter ISO code
            if len(country_code) > 2 and "," in country_code:
                country_code = country_code.split(",")[-1].strip()
            org_name = " ".join(parts[1:]).strip()
            # Strip trailing ", CC" from org_name if present
            if org_name.endswith(f", {country_code}"):
                org_name = org_name[:-len(f", {country_code}")].strip()
            elif org_name.endswith(f",{country_code}"):
                org_name = org_name[:-len(f",{country_code}")].strip()
            records.append({
                "asn": asn,
                "country_code": country_code,
                "country_org": org_name,
            })

    df = pd.DataFrame(records)
    # Deduplicate: keep first entry per ASN
    df = df.drop_duplicates(subset=["asn"], keep="first")
    df = df.sort_values("asn").reset_index(drop=True)
    print(f"  Loaded country mapping: {len(df)} ASes, "
          f"{df['country_code'].nunique()} unique countries")
    top_countries = df["country_code"].value_counts().head(10)
    print(f"  Top 10 countries: {dict(top_countries)}")
    return df


def build_country_stats(df: pd.DataFrame, category: str,
                        min_as_per_country: int = 3,
                        min_communities: int = 10) -> pd.DataFrame:
    """Group by country_code and compute per-country community statistics.

    Parameters
    ----------
    df : DataFrame
        Must contain columns: country_code, total, {category}_ratio, entropy_norm
    category : str
        Primary category name (e.g. 'action')
    min_as_per_country : int
        Minimum number of ASes per country for inclusion in stats
    min_communities : int
        Minimum total communities per country for inclusion

    Returns
    -------
    DataFrame with per-country aggregates, sorted by n_as descending.
    """
    if "country_code" not in df.columns:
        raise KeyError("DataFrame missing 'country_code' column. "
                       "Merge country data before calling build_country_stats.")

    groups = df.groupby("country_code")
    rows = []
    categories = sorted(set(
        c.replace("_ratio", "") for c in df.columns
        if c.endswith("_ratio") and not c.startswith("dominant")
    ))

    for cc, grp in groups:
        n_as = len(grp)
        total_comm = int(grp["total"].sum())
        if n_as < min_as_per_country or total_comm < min_communities:
            continue

        row = {"country_code": cc, "n_as": n_as, "total_communities": total_comm}

        for cat in categories:
            ratio_col = f"{cat}_ratio"
            if ratio_col in grp.columns:
                vals = grp[ratio_col].dropna()
                row[f"mean_{cat}_ratio"] = round(float(vals.mean()), 6) if len(vals) > 0 else 0.0
                row[f"std_{cat}_ratio"] = round(float(vals.std()), 6) if len(vals) > 1 else 0.0
                row[f"median_{cat}_ratio"] = round(float(vals.median()), 6) if len(vals) > 0 else 0.0

        # Dominant category (by mean ratio)
        if categories:
            row["dominant_class"] = max(
                categories, key=lambda c: row.get(f"mean_{c}_ratio", 0.0)
            )

        # Mean entropy
        if "entropy_norm" in grp.columns:
            ent_vals = grp["entropy_norm"].dropna()
            row["mean_entropy_norm"] = round(float(ent_vals.mean()), 6) if len(ent_vals) > 0 else 0.0
            row["std_entropy_norm"] = round(float(ent_vals.std()), 6) if len(ent_vals) > 1 else 0.0

        # Mean rank
        if "rank" in grp.columns:
            rank_vals = grp["rank"].dropna()
            row["mean_rank"] = round(float(rank_vals.mean()), 2) if len(rank_vals) > 0 else None
            row["median_rank"] = round(float(rank_vals.median()), 2) if len(rank_vals) > 0 else None

        rows.append(row)

    result = pd.DataFrame(rows)
    if len(result) == 0:
        print("  WARNING: No countries met the minimum thresholds.")
        return result

    result = result.sort_values("n_as", ascending=False).reset_index(drop=True)
    print(f"  Country stats: {len(result)} countries (>= {min_as_per_country} ASes, "
          f">= {min_communities} communities)")
    return result


def assign_rank_bin(rank: int) -> str:
    """Map a raw CAIDA rank to a human-readable bin label."""
    if pd.isna(rank) or rank < 1:
        return "Unknown"
    for lo, hi, label in RANK_BINS:
        if hi is None or rank <= hi:
            return label
    return "Unknown"


# ====================================================================
# Plotting
# ====================================================================

def _adaptive_legend_sizes(totals: np.ndarray, n: int = 3) -> list:
    """Pick n nice round numbers spanning the actual data range of community counts.

    Avoids showing legend entries for sizes that don't exist in the data
    (e.g. showing "10" when min_communities threshold is 100).
    """
    lo, hi = totals.min(), totals.max()
    if lo == hi:
        return [int(lo)]
    nice = [1, 2, 5, 10, 20, 50, 100, 200, 500,
            1000, 2000, 5000, 10000, 20000, 50000, 100000]
    candidates = [v for v in nice if lo <= v <= hi]
    # Always include the actual min and max for context
    if not candidates:
        return [int(lo), int(np.median(totals)), int(hi)]
    # Pick up to n well-spaced values
    if len(candidates) <= n:
        return candidates
    idx = np.linspace(0, len(candidates) - 1, n, dtype=int)
    return [candidates[i] for i in idx]


def _add_correlation_annotation(ax, x, y):
    """Add Spearman rank correlation annotation to a plot."""
    mask = pd.notna(x) & pd.notna(y)
    if mask.sum() < 3:
        return
    r, p = stats.spearmanr(x[mask], y[mask])
    text = f"Spearman ρ = {r:.3f}"
    if p < 0.001:
        text += " (p < 0.001)"
    elif p < 0.01:
        text += f" (p = {p:.3f})"
    elif p < 0.05:
        text += f" (p = {p:.3f})"
    else:
        text += f" (p = {p:.3f}, n.s.)"
    ax.text(0.97, 0.03, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))


def plot_rank_vs_ratio(df: pd.DataFrame, category: str, output_dir: str):
    """Scatter plot: AS rank (log) vs category ratio, sized by community count.

    Saves both PDF and PNG.
    """
    df = df.dropna(subset=["rank", f"{category}_ratio"]).copy()
    if len(df) == 0:
        print(f"  [SKIP] rank_vs_{category}_ratio: no data after filtering")
        return

    # Set font to unified academic style
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['DejaVu Serif']

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Size and color both encode Community count (redundant encoding for emphasis)
    # Size: sqrt for area-proportional, Color: log1p for perceptual uniformity
    sizes = np.sqrt(df["total"].clip(lower=1)) * 10
    colors = np.log1p(df["total"])

    scatter = ax.scatter(
        df["rank"], df[f"{category}_ratio"],
        s=sizes, c=colors, cmap="viridis", alpha=0.5, edgecolors="k", linewidth=0.12,
    )

    ax.set_xscale("log")
    ax.set_xlabel("AS Rank (log scale)", fontsize=20, fontweight='bold', fontfamily='serif')
    ax.set_ylabel(f"{category.capitalize()} Ratio", fontsize=20, fontweight='bold', fontfamily='serif')

    # Grid lines (behind data)
    ax.set_axisbelow(True)
    ax.grid(True, which='major', linestyle='-', linewidth=0.4, alpha=0.5, color='gray')
    ax.grid(True, which='minor', linestyle='--', linewidth=0.2, alpha=0.3, color='gray')

    log_rank = np.log10(df["rank"].values)
    ratio = df[f"{category}_ratio"].values
    mask = np.isfinite(log_rank) & np.isfinite(ratio)

    # Smoothing spline
    if mask.sum() >= 6:
        # Sort by log_rank (required for UnivariateSpline)
        x_masked = log_rank[mask]
        y_masked = ratio[mask]
        order = np.argsort(x_masked)
        x_sorted = x_masked[order]
        y_sorted = y_masked[order]
        # Smoothing factor proportional to data size; larger s = smoother
        s_smooth = max(len(x_sorted) * 0.08, 1.0)
        try:
            spline = UnivariateSpline(x_sorted, y_sorted, s=s_smooth, k=3)
            x_spline = np.linspace(x_sorted.min(), x_sorted.max(), 200)
            y_spline = spline(x_spline)
            ax.plot(10**x_spline, y_spline, "g-", linewidth=1.8, alpha=0.85,
                    label="Smoothing spline (non-linear)")
        except Exception:
            pass  # fallback: skip spline if data too sparse

    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("# Community (log scale)", fontsize=18, fontweight='bold', fontfamily='serif')
    cbar.ax.tick_params(labelsize=18)

    # X and Y axis ticks - bold and enlarged
    plt.xticks(fontsize=18, fontweight='bold')
    plt.yticks(fontsize=18, fontweight='bold')

    # Legend for size — adaptive to actual data range
    legend_sizes = _adaptive_legend_sizes(df["total"].values)
    legend_handles = [
        plt.scatter([], [], s=np.sqrt(s)*10, c="gray", alpha=0.5, edgecolors="k", linewidth=0.12)
        for s in legend_sizes
    ] if len(legend_sizes) > 0 else []

    leg = ax.legend(legend_handles, [f"{s}" for s in legend_sizes],
                    title="Communities",
                    loc="upper left",
                    framealpha=1.0,
                    fontsize=8,
                    title_fontsize=10,
                    handlelength=1.5,
                    handleheight=1.0,
                    handletextpad=0.5,
                    borderpad=0.8,
                    labelspacing=0.8,
                    columnspacing=0.5,
                    borderaxespad=0.8,
                    prop={'family': 'serif', 'weight': 'bold', 'size': 8},
                    edgecolor='black',
                    facecolor='white',
                    fancybox=False,
                    shadow=False)
    leg.get_title().set_fontweight('bold')

    # Re-add the spline legend entry after size legend
    if mask.sum() >= 6:
        ax.add_artist(leg)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fpath = os.path.join(output_dir, f"rank_vs_{category}_ratio.{fmt}")
        fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved rank_vs_{category}_ratio.{{pdf,png}}")


def plot_binned_analysis(df: pd.DataFrame, category: str, output_dir: str):
    """Bar chart of mean category ratio per rank bin with swarm overlay.

    Also saves the underlying binned statistics as CSV.
    """
    df = df.dropna(subset=["rank"]).copy()
    if len(df) == 0:
        print(f"  [SKIP] binned_{category}: no data after filtering")
        return

    df["rank_bin"] = df["rank"].apply(assign_rank_bin)

    # Ensure consistent bin ordering
    bin_order = [label for _, _, label in RANK_BINS if label in df["rank_bin"].values]
    if "Unknown" in df["rank_bin"].values:
        bin_order.append("Unknown")

    # Compute per-bin statistics
    bin_stats = []
    for b in bin_order:
        g = df[df["rank_bin"] == b]
        vals = g[f"{category}_ratio"]
        if len(vals) == 0:
            continue
        bin_stats.append({
            "rank_bin": b,
            "n_as": len(g),
            "mean_ratio": float(np.mean(vals)),
            "std_ratio": float(np.std(vals)),
            "sem_ratio": float(stats.sem(vals)) if len(vals) > 1 else 0.0,
            "median_ratio": float(np.median(vals)),
            "total_communities": int(g["total"].sum()),
        })
    stats_df = pd.DataFrame(bin_stats)
    stats_df.to_csv(os.path.join(output_dir, f"binned_{category}_stats.csv"), index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(len(bin_stats) * 1.6 + 2, 5.5))

    x = np.arange(len(bin_stats))
    means = stats_df["mean_ratio"].values
    sems = stats_df["sem_ratio"].values
    counts = stats_df["n_as"].values

    bars = ax.bar(x, means, yerr=sems, capsize=5, color="steelblue", alpha=0.75,
                  edgecolor="k", linewidth=0.5, error_kw={"linewidth": 1.2})

    # Overlay swarm of individual AS points
    for i, b in enumerate(stats_df["rank_bin"]):
        vals = df[df["rank_bin"] == b][f"{category}_ratio"].dropna().values
        if len(vals) > 0:
            jitter = np.random.default_rng(42).uniform(-0.25, 0.25, len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=12, c="darkred",
                       alpha=0.35, edgecolors="none", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={int(c)})" for b, c in zip(stats_df["rank_bin"], counts)],
                       fontsize=9)
    ax.set_ylabel(f"Mean {category} ratio")
    ax.set_title(f"{category.capitalize()} Ratio by AS Rank Group"
                 f"\n(error bars = ±1 SEM)")
    ax.set_ylim(0, 1.05)

    # Annotate bars with mean values
    for i, (bar, m) in enumerate(zip(bars, means)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + sems[i] + 0.02,
                f"{m:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fpath = os.path.join(output_dir, f"binned_{category}_ratio.{fmt}")
        fig.savefig(fpath, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved binned_{category}_ratio.{{pdf,png}} + binned_{category}_stats.csv")


def plot_summary_figure(df: pd.DataFrame, category: str, output_dir: str):
    """Multi-panel summary figure combining scatter + binned + histogram.

    Top row: scatter (rank vs ratio) + histogram of ratios
    Bottom row: binned bar chart spanning full width
    """
    df = df.dropna(subset=["rank", f"{category}_ratio"]).copy()
    if len(df) == 0:
        print(f"  [SKIP] summary figure: no data")
        return

    df["rank_bin"] = df["rank"].apply(assign_rank_bin)
    bin_order = [label for _, _, label in RANK_BINS if label in df["rank_bin"].values]

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.35, wspace=0.3)

    # ── Panel A: Rank vs ratio scatter ──
    ax_a = fig.add_subplot(gs[0, 0])
    sizes = np.sqrt(df["total"].clip(lower=1)) * 6
    colors = np.log1p(df["total"])
    ax_a.scatter(df["rank"], df[f"{category}_ratio"], s=sizes, c=colors,
                 cmap="viridis", alpha=0.5, edgecolors="k", linewidth=0.1)
    ax_a.set_xscale("log")
    ax_a.set_xlabel("CAIDA AS Rank (log)")
    ax_a.set_ylabel(f"{category} ratio")
    ax_a.set_title(f"A. Rank vs {category.capitalize()} Ratio"
                   f"\n(≥ {int(df['total'].min())} communities per AS)")
    log_rank = np.log10(df["rank"].values)
    ratio = df[f"{category}_ratio"].values
    mask = np.isfinite(log_rank) & np.isfinite(ratio)

    if mask.sum() >= 6:
        x_masked = log_rank[mask]
        y_masked = ratio[mask]
        order = np.argsort(x_masked)
        x_sorted = x_masked[order]
        y_sorted = y_masked[order]
        try:
            spline = UnivariateSpline(x_sorted, y_sorted, s=max(len(x_sorted)*0.08, 1.0), k=3)
            xs = np.linspace(x_sorted.min(), x_sorted.max(), 200)
            ax_a.plot(10**xs, spline(xs), "g-", lw=1.5, alpha=0.85, label="Spline")
        except Exception:
            pass

    ax_a.legend(fontsize=7)

    # ── Panel B: Histogram of category ratios ──
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.hist(df[f"{category}_ratio"], bins=30, color="steelblue", alpha=0.75,
              edgecolor="k", linewidth=0.3)
    ax_b.axvline(df[f"{category}_ratio"].mean(), color="red", linestyle="--", linewidth=1.5,
                 label=f"Mean = {df[f'{category}_ratio'].mean():.3f}")
    ax_b.axvline(df[f"{category}_ratio"].median(), color="darkorange", linestyle="--", linewidth=1.5,
                 label=f"Median = {df[f'{category}_ratio'].median():.3f}")
    ax_b.set_xlabel(f"{category} ratio")
    ax_b.set_ylabel("Number of ASes")
    ax_b.set_title(f"B. Distribution of {category.capitalize()} Ratio per AS")
    ax_b.legend(fontsize=8)

    # ── Panel C: Binned bar chart (full width) ──
    ax_c = fig.add_subplot(gs[1, :])
    bin_stats = []
    for b in bin_order:
        g = df[df["rank_bin"] == b]
        vs = g[f"{category}_ratio"]
        bin_stats.append({"bin": b, "mean": np.mean(vs), "sem": stats.sem(vs) if len(vs) > 1 else 0,
                          "n": len(g)})
    xs = np.arange(len(bin_stats))
    ax_c.bar(xs, [s["mean"] for s in bin_stats],
             yerr=[s["sem"] for s in bin_stats], capsize=6,
             color="steelblue", alpha=0.75, edgecolor="k", linewidth=0.5)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([f"{s['bin']}\n(n={s['n']})" for s in bin_stats], fontsize=9)
    ax_c.set_ylabel(f"Mean {category} ratio")
    ax_c.set_title(f"C. {category.capitalize()} Ratio by AS Rank Group (±1 SEM)")
    ax_c.set_ylim(0, 1.05)

    fig.suptitle(f"Community Category Analysis - {category.capitalize()} Ratio by AS Rank"
                 f"\n({len(df)} ASes, {int(df['total'].sum()):,} communities total)",
                 fontsize=13, fontweight="bold", y=1.01)

    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"summary_{category}.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved summary_{category}.{{pdf,png}}")


def plot_entropy_analysis(df: pd.DataFrame, output_dir: str):
    """Plot normalised entropy vs AS rank (measures category mixed-ness)."""
    if "entropy_norm" not in df.columns or df["entropy_norm"].dropna().empty:
        print("  [SKIP] entropy plot: no entropy data")
        return

    dfe = df.dropna(subset=["rank", "entropy_norm"]).copy()
    if len(dfe) < 3:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sizes = np.sqrt(dfe["total"].clip(lower=1)) * 8
    ax.scatter(dfe["rank"], dfe["entropy_norm"], s=sizes, c="steelblue",
               alpha=0.5, edgecolors="k", linewidth=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("CAIDA AS Rank (log scale)")
    ax.set_ylabel("Normalised Entropy (0 = pure, 1 = uniform)")
    ax.set_title("Category Distribution Entropy vs AS Rank")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)
    _add_correlation_annotation(ax, np.log10(dfe["rank"].values), dfe["entropy_norm"].values)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"entropy_vs_rank.{fmt}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved entropy_vs_rank.{{pdf,png}}")


# ====================================================================
# Country-level plots
# ====================================================================

def plot_country_bar(country_df: pd.DataFrame, category: str, output_dir: str,
                     top_n: int = 20):
    """Horizontal bar chart: top-N countries by mean category ratio.

    Bars sorted by ratio, with SEM error bars. Saves PDF + PNG.
    """
    if len(country_df) == 0:
        print(f"  [SKIP] country_bar: no country data")
        return

    df = country_df.nlargest(top_n, "n_as").sort_values(
        f"mean_{category}_ratio", ascending=True
    )
    if len(df) == 0:
        return

    fig, ax = plt.subplots(figsize=(7, max(5, len(df) * 0.32)))

    y_pos = range(len(df))
    means = df[f"mean_{category}_ratio"].values
    stds = df.get(f"std_{category}_ratio", pd.Series([0] * len(df))).values
    # SEM = std / sqrt(n_as)
    sems = [s / max(np.sqrt(n), 1) for s, n in zip(stds, df["n_as"].values)]

    bars = ax.barh(y_pos, means, xerr=sems, capsize=3, color="steelblue",
                   alpha=0.8, edgecolor="k", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["country_code"].values, fontsize=8)
    ax.set_xlabel(f"Mean {category} ratio")
    ax.set_title(f"Top {top_n} Countries by Mean {category.capitalize()} Ratio"
                 f"\n(error bars = ±1 SEM, sorted by AS count)")
    ax.set_xlim(0, min(1.05, means.max() + 3 * max(sems) + 0.05))

    # Annotate bars with n_as
    for i, (bar, n, m) in enumerate(zip(bars, df["n_as"], means)):
        ax.text(m + sems[i] + 0.01, bar.get_y() + bar.get_height() / 2,
                f"n={n}", va="center", fontsize=7)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"country_{category}_ratio.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved country_{category}_ratio.{{pdf,png}}")


def plot_rank_country_heatmap(df: pd.DataFrame, category: str, output_dir: str,
                              min_as_per_country: int = 3):
    """Heatmap: Rank bin x Country of mean category ratio.

    Only countries with >= min_as_per_country ASes are shown.
    """
    if "country_code" not in df.columns or "rank" not in df.columns:
        print(f"  [SKIP] rank_country_heatmap: missing country_code or rank columns")
        return

    df = df.dropna(subset=["rank", f"{category}_ratio"]).copy()
    if len(df) == 0:
        return

    df["rank_bin"] = df["rank"].apply(assign_rank_bin)
    bin_order = [l for _, _, l in RANK_BINS if l in df["rank_bin"].values]

    # Pivot: rank_bin x country_code
    pivot = df.groupby(["rank_bin", "country_code"])[f"{category}_ratio"].agg(
        ["mean", "count"]
    ).reset_index()
    pivot = pivot[pivot["count"] >= min_as_per_country]

    # Select top countries by total AS count
    country_counts = df["country_code"].value_counts()
    top_countries = country_counts.head(15).index.tolist()
    pivot = pivot[pivot["country_code"].isin(top_countries)]

    if len(pivot) == 0:
        return

    heatmap_data = pivot.pivot(index="rank_bin", columns="country_code", values="mean")
    # Reorder rows and columns
    heatmap_data = heatmap_data.reindex(index=[b for b in bin_order if b in heatmap_data.index])
    heatmap_data = heatmap_data[sorted(heatmap_data.columns, key=lambda c: -country_counts.get(c, 0))]

    if heatmap_data.empty or heatmap_data.shape[0] < 2:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(heatmap_data.columns) * 0.5),
                                    max(4, len(heatmap_data) * 0.6)))

    sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="RdYlGn",
                vmin=0, vmax=1, linewidths=0.5, ax=ax,
                cbar_kws={"label": f"Mean {category} ratio"})
    ax.set_title(f"{category.capitalize()} Ratio: Rank Group × Country"
                 f"\n(≥ {min_as_per_country} ASes per cell)")
    ax.set_xlabel("Country")
    ax.set_ylabel("AS Rank Group")

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"rank_country_heatmap_{category}.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved rank_country_heatmap_{category}.{{pdf,png}}")


def _select_label_countries(df: pd.DataFrame, category: str,
                            min_n_as_label: int = 30,
                            max_extra_labels: int = 20) -> pd.DataFrame:
    """Select countries for scatter-plot labelling.

    Strategy:
      (a) n_as >= min_n_as_label — always labelled (statistically reliable core),
      (b) positional extremes per quadrant: ratio & entropy top/bottom,
      (c) y-axis soft extremes: entropy outside [p10, p90],
      (d) y-axis hard extremes: entropy <0.2 or >0.9 (always, bypass cap),
    Rules (b)+(c) are capped at max_extra_labels beyond the (a) core.
    Always excludes ZZ (Reserved/unrouted ASes).

    Returns a subset DataFrame of countries to label.
    """
    df = df[df["country_code"] != "ZZ"].copy()
    if len(df) == 0:
        return df

    ratio_col = f"mean_{category}_ratio"
    ent_col = "mean_entropy_norm"

    # (a) n_as >= threshold — core statistically reliable countries (always)
    core_set = set(df[df["n_as"] >= min_n_as_label].index.tolist())

    supplementary = set()

    # (b) distributional extremes: outlier countries on either axis
    ent_vals = df[ent_col].dropna()
    if len(ent_vals) >= 10:
        lo, hi = ent_vals.quantile(0.05), ent_vals.quantile(0.95)
        for idx in df.index:
            ent_val = df.loc[idx, ent_col]
            if pd.notna(ent_val) and (ent_val < lo or ent_val > hi):
                supplementary.add(idx)


    ratio_vals = df[ratio_col].dropna()
    if len(ratio_vals) >= 10:
        lo, hi = ratio_vals.quantile(0.05), ratio_vals.quantile(0.95)
        for idx in df.index:
            ratio_val = df.loc[idx, ratio_col]
            if pd.notna(ratio_val) and (ratio_val < lo or ratio_val > hi):
                supplementary.add(idx)

    # Build result: core always, supplementary up to max_extra_labels
    supplementary = supplementary - core_set
    others_sorted = df.loc[list(supplementary)].sort_values(
        "n_as", ascending=False
    ).index.tolist()

    final_idx = list(df.loc[list(core_set)].sort_values("n_as", ascending=False).index)
    for i in others_sorted:
        if len(final_idx) - len(core_set) >= max_extra_labels:
            break
        if i not in final_idx:
            final_idx.append(i)

    result = df.loc[final_idx].drop_duplicates()
    return result.sort_values("n_as", ascending=False)


def _monte_carlo_label_placement(transform, points, n_trials: int = 300):
    """Randomised label placement with overlap minimisation.

    points: list of (cc, x, y, n_as) in data coordinates.
    transform: ax.transData for data → display coords.

    For each trial, assign a random angle to each label (drawn from 16 discrete
    directions), compute total pairwise overlap area, and keep the configuration
    with minimal overlap.

    Returns dict: country_code → (dx_points, dy_points)
    """
    n = len(points)
    n_angles = 16
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    rng = np.random.default_rng(42)

    # Pre-compute display centres
    disp_pts = np.array([transform.transform((x, y)) for _, x, y, _ in points])

    # Label size estimates in display pixels
    lbl_sizes = np.array([
        (max(len(cc) * 4.2, 14), 9) for cc, _, _, _ in points
    ])  # (w, h) pairs

    best_offsets = None
    best_score = float("inf")

    for _ in range(n_trials):
        # Assign random angles
        chosen = rng.integers(0, n_angles, size=n)
        # Compute display offsets
        base_dist = 20.0
        offsets = np.column_stack([
            np.cos(angles[chosen]) * base_dist,
            np.sin(angles[chosen]) * base_dist,
        ])

        # Compute label rectangles in display coords
        label_centres = disp_pts + offsets
        half_w = lbl_sizes[:, 0] / 2
        half_h = lbl_sizes[:, 1] / 2
        rects = np.column_stack([
            label_centres[:, 0] - half_w,  # x0
            label_centres[:, 1] - half_h,  # y0
            label_centres[:, 0] + half_w,  # x1
            label_centres[:, 1] + half_h,  # y1
        ])

        # Score: sum of pairwise overlap areas
        total_overlap = 0.0
        for i in range(n):
            xi0, yi0, xi1, yi1 = rects[i]
            for j in range(i + 1, n):
                ox0 = max(xi0, rects[j, 0])
                oy0 = max(yi0, rects[j, 1])
                ox1 = min(xi1, rects[j, 2])
                oy1 = min(yi1, rects[j, 3])
                if ox0 < ox1 and oy0 < oy1:
                    total_overlap += (ox1 - ox0) * (oy1 - oy0)

        if total_overlap < best_score:
            best_score = total_overlap
            best_offsets = {points[i][0]: (float(offsets[i, 0]), float(offsets[i, 1]))
                            for i in range(n)}
            if total_overlap == 0:
                break

    return best_offsets


def plot_country_scatter(country_df: pd.DataFrame, category: str, output_dir: str,
                         n_monte_carlo: int = 300):
    """Bubble scatter: mean {category} ratio vs mean entropy per country.

    Drops ZZ. Labels representative countries using Monte Carlo randomised
    placement to minimise label overlap. Multiple trials are attempted; the
    configuration with least overlap is saved.
    """
    df = country_df[country_df["country_code"] != "ZZ"].copy()
    df = df.dropna(subset=[f"mean_{category}_ratio", "mean_entropy_norm"])
    if len(df) < 3:
        print(f"  [SKIP] country_scatter: need >= 3 countries (after removing ZZ)")
        return

    fig, ax = plt.subplots(figsize=(10, 7))

    sizes = np.sqrt(df["n_as"].clip(lower=1)) * 30
    ax.scatter(df[f"mean_{category}_ratio"], df["mean_entropy_norm"],
               s=sizes, c="#31688E", alpha=0.5, edgecolors="k", linewidth=0.12)

    ax.set_xlabel(f"Mean {category.capitalize()} Ratio", fontsize=25, fontweight='bold', fontfamily='serif')
    ax.set_ylabel("Mean Entropy", fontsize=25, fontweight='bold', fontfamily='serif')
    ax.set_ylim(-0.02, 1.02)

    # Axis ticks — font size and bold consistent with plot_rank_vs_ratio
    plt.xticks(fontsize=20, fontweight='bold')
    plt.yticks(fontsize=20, fontweight='bold')

    # Grid lines (behind data)
    ax.set_axisbelow(True)
    ax.grid(True, which='major', linestyle='-', linewidth=0.4, alpha=0.5, color='gray')
    ax.grid(True, which='minor', linestyle='--', linewidth=0.2, alpha=0.3, color='gray')

    # Quadrant lines (median split of x/y axes)
    median_ratio = df[f"mean_{category}_ratio"].median()
    median_ent = df["mean_entropy_norm"].median()
    ax.axvline(median_ratio, color="black", linestyle=":", alpha=0.6, linewidth=1.2)
    ax.axhline(median_ent, color="black", linestyle=":", alpha=0.6, linewidth=1.2)

    # Quadrant labels
    q_label_kw = dict(fontsize=18, fontweight='bold', fontfamily='serif', color='black')
    ax.text(0.02, 0.98, "Q2: info-mixed", transform=ax.transAxes, va="top", **q_label_kw)
    ax.text(0.97, 0.98, "Q1: action-mixed", transform=ax.transAxes, va="top", ha="right", **q_label_kw)
    ax.text(0.02, 0.02, "Q3: info-specialized", transform=ax.transAxes, va="bottom", **q_label_kw)
    ax.text(0.97, 0.02, "Q4: action-specialized", transform=ax.transAxes, va="bottom", ha="right", **q_label_kw)

    # Select countries to label
    labels_df = _select_label_countries(df, category)

    # Monte Carlo randomised label placement
    fig.canvas.draw()
    transform = ax.transData
    points = [(row["country_code"],
               row[f"mean_{category}_ratio"],
               row["mean_entropy_norm"],
               int(row["n_as"]))
              for _, row in labels_df.iterrows()]
    offsets = _monte_carlo_label_placement(transform, points, n_trials=n_monte_carlo)

    # Draw labels
    for _, row in labels_df.iterrows():
        cc = row["country_code"]
        x = row[f"mean_{category}_ratio"]
        y = row["mean_entropy_norm"]
        n_as = int(row["n_as"])
        dx, dy = offsets.get(cc, (0, 20))

        # Ensure label offset clears the bubble: offset >= bubble_radius + fixed_gap
        bubble_radius_pt = np.sqrt(np.sqrt(n_as) * 30) / 2
        min_dist = bubble_radius_pt + 10  # 10pt fixed gap beyond bubble edge
        cur_dist = np.sqrt(dx**2 + dy**2)
        if cur_dist > 0 and cur_dist < min_dist:
            scale = min_dist / cur_dist
            dx, dy = dx * scale, dy * scale
            offsets[cc] = (dx, dy)

        ax.annotate(cc, (x, y),
                    fontsize=10,
                    fontweight="bold",
                    fontfamily="serif",
                    xytext=(dx, dy), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="wheat",
                              alpha=0.82, edgecolor="darkgoldenrod", linewidth=0.4),
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.8,
                                    connectionstyle="arc3,rad=0.03"))

    # Size legend (bubble area ∝ number of ASes per country)
    legend_sizes = _adaptive_legend_sizes(df["n_as"].values)
    legend_handles = [
        plt.scatter([], [], s=np.sqrt(s) * 30, c="#31688E", alpha=0.5,
                    edgecolors="k", linewidth=0.12)
        for s in legend_sizes
    ] if len(legend_sizes) > 0 else []
    ax.legend(legend_handles, [f"{s} ASes" for s in legend_sizes],
              loc="lower left",
              bbox_to_anchor=(0.24, 0.06),
              framealpha=1.0,
              fontsize=10,
              ncol=len(legend_sizes),
              handlelength=2.0,
              handletextpad=1.0,
              borderpad=1.2,
              labelspacing=1.0,
              columnspacing=1.2,
              borderaxespad=0.8,
              prop={'family': 'serif', 'weight': 'bold', 'size': 9},
              edgecolor='black',
              facecolor='white',
              fancybox=False,
              shadow=False)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        fig.savefig(os.path.join(output_dir, f"country_scatter_{category}.{fmt}"),
                    bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved country_scatter_{category}.{{pdf,png}} (ZZ excluded, "
          f"{len(labels_df)} countries labelled)")


# ====================================================================
# Report generation
# ====================================================================

def generate_statistics(df: pd.DataFrame, category: str) -> dict:
    """Compute summary statistics for the analysis."""
    dfe = df.dropna(subset=["rank", f"{category}_ratio"])
    stats_dict = {
        "n_as_total": len(dfe),
        "n_communities_total": int(dfe["total"].sum()),
        f"mean_{category}_ratio": round(float(dfe[f"{category}_ratio"].mean()), 6),
        f"median_{category}_ratio": round(float(dfe[f"{category}_ratio"].median()), 6),
        f"std_{category}_ratio": round(float(dfe[f"{category}_ratio"].std()), 6),
    }

    # Spearman correlation: rank vs category ratio
    mask = pd.notna(dfe["rank"]) & pd.notna(dfe[f"{category}_ratio"])
    if mask.sum() >= 3:
        r, p = stats.spearmanr(dfe.loc[mask, "rank"], dfe.loc[mask, f"{category}_ratio"])
        stats_dict["spearman_r_rank_vs_ratio"] = round(float(r), 6)
        stats_dict["spearman_p"] = float(p)

    # Per rank-bin statistics
    dfe["rank_bin"] = dfe["rank"].apply(assign_rank_bin)
    bin_order = [label for _, _, label in RANK_BINS if label in dfe["rank_bin"].values]
    bin_stats = {}
    for b in bin_order:
        g = dfe[dfe["rank_bin"] == b]
        vs = g[f"{category}_ratio"]
        if len(vs) == 0:
            continue
        bin_stats[b] = {
            "n_as": int(len(g)),
            "total_communities": int(g["total"].sum()),
            "mean_ratio": round(float(vs.mean()), 6),
            "std_ratio": round(float(vs.std()), 6),
            "median_ratio": round(float(vs.median()), 6),
        }
    stats_dict["per_rank_bin"] = bin_stats

    return stats_dict


def print_report(df: pd.DataFrame, category: str, min_comm: int,
                 country_df: pd.DataFrame = None, min_as_per_country: int = 3):
    """Print a formatted analysis summary to console.

    Parameters
    ----------
    df : DataFrame with per-AS statistics
    category : primary category name
    min_comm : minimum communities per AS threshold (for display)
    country_df : optional per-country stats DataFrame
    min_as_per_country : minimum ASes per country threshold (for display)
    """
    n_as = len(df)
    n_comm = int(df["total"].sum())
    print("\n" + "=" * 60)
    print("  COMMUNITY ANALYSIS REPORT")
    print("=" * 60)
    print(f"  ASes (≥{min_comm} communities): {n_as}")
    print(f"  Total communities:        {n_comm:,}")
    print(f"  Mean communities per AS:   {df['total'].mean():.1f}")
    print(f"  Median communities per AS: {df['total'].median():.0f}")

    print(f"\n  {category.capitalize()} Ratio Statistics:")
    ratio = df[f"{category}_ratio"].dropna()
    print(f"    Mean:   {ratio.mean():.4f}")
    print(f"    Median: {ratio.median():.4f}")
    print(f"    Std:    {ratio.std():.4f}")

    # Per rank bin
    dfb = df.dropna(subset=["rank"]).copy()
    dfb["rank_bin"] = dfb["rank"].apply(assign_rank_bin)
    bin_order = [label for _, _, label in RANK_BINS if label in dfb["rank_bin"].values]
    print(f"\n  {category.capitalize()} Ratio by Rank Group:")
    print(f"  {'Rank Group':<12s} {'N AS':>6s} {'Mean':>8s} {'Std':>8s} {'Median':>8s}")
    print("  " + "-" * 48)
    for b in bin_order:
        g = dfb[dfb["rank_bin"] == b]
        vs = g[f"{category}_ratio"]
        if len(vs) == 0:
            continue
        print(f"  {b:<12s} {len(g):6d} {vs.mean():8.4f} {vs.std():8.4f} {vs.median():8.4f}")

    # ── Country-level statistics (if available) ──
    if country_df is not None and len(country_df) > 0:
        print(f"\n  Country-Level Statistics (≥{min_as_per_country} ASes per country):")
        print(f"  {'Country':>8s}  {'N_AS':>5s}  {'Mean':>8s}  {'Std':>8s}  "
              f"{'Entropy':>8s}  {'Dominant':>10s}")
        print("  " + "-" * 60)
        for _, row in country_df.head(20).iterrows():
            dom = row.get("dominant_class", "?")
            ent = row.get("mean_entropy_norm", float("nan"))
            ent_str = f"{ent:.4f}" if pd.notna(ent) else "N/A"
            print(f"  {row['country_code']:>8s}  {row['n_as']:5d}  "
                  f"{row[f'mean_{category}_ratio']:8.4f}  "
                  f"{row.get(f'std_{category}_ratio', 0):8.4f}  "
                  f"{ent_str:>8s}  {dom:>10s}")
        if len(country_df) > 20:
            print(f"  ... ({len(country_df) - 20} more countries, see per_country_stats.csv)")

        # Top / bottom countries by ratio
        top_c = country_df.nlargest(5, f"mean_{category}_ratio")
        print(f"\n  Top 5 Countries by Mean {category.capitalize()} Ratio:")
        for _, row in top_c.iterrows():
            print(f"    {row['country_code']:>6s}  ratio={row[f'mean_{category}_ratio']:.4f}  "
                  f"std={row.get(f'std_{category}_ratio', 0):.4f}  n_as={row['n_as']}")

        bot_c = country_df.nsmallest(5, f"mean_{category}_ratio")
        print(f"\n  Bottom 5 Countries by Mean {category.capitalize()} Ratio:")
        for _, row in bot_c.iterrows():
            print(f"    {row['country_code']:>6s}  ratio={row[f'mean_{category}_ratio']:.4f}  "
                  f"std={row.get(f'std_{category}_ratio', 0):.4f}  n_as={row['n_as']}")

    # Top / bottom AS by ratio
    print(f"\n  Top 10 AS by {category} ratio (highest):")
    top10 = df.nlargest(10, f"{category}_ratio")
    for _, row in top10.iterrows():
        org = str(row.get("org_name", "")) or ""
        rk = row.get("rank", None)
        rk_str = str(int(rk)) if pd.notna(rk) else "?"
        cc = str(row.get("country_code", "")) or ""
        print(f"    AS{str(row['asn']):>8s}  rank={rk_str:>8s}  "
              f"ratio={row[f'{category}_ratio']:.4f}  n={int(row['total'])}  "
              f"country={cc:<4s}  org={org[:35]}")

    print(f"\n  Bottom 10 AS by {category} ratio (lowest):")
    bot10 = df.nsmallest(10, f"{category}_ratio")
    for _, row in bot10.iterrows():
        org = str(row.get("org_name", "")) or ""
        rk = row.get("rank", None)
        rk_str = str(int(rk)) if pd.notna(rk) else "?"
        cc = str(row.get("country_code", "")) or ""
        print(f"    AS{str(row['asn']):>8s}  rank={rk_str:>8s}  "
              f"ratio={row[f'{category}_ratio']:.4f}  n={int(row['total'])}  "
              f"country={cc:<4s}  org={org[:35]}")

    print("\n" + "=" * 60)


# ====================================================================
# Main
# ====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Analyse community category distribution by AS, joined with CAIDA rank data."
    )
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to model prediction CSV (output of predict.py)")
    parser.add_argument("--as_rank_path", type=str, default=None,
                        help="Path to asns.jsonl (CAIDA AS rank data). "
                             "If not given, tries to use Config.data_path + as_rank_filename.")
    parser.add_argument("--category", type=str, default=None,
                        help="Primary category to analyse (e.g. 'action'). "
                             "Default: first category column found (alphabetically first).")
    parser.add_argument("--min_communities", type=int, default=10,
                        help="Minimum communities per AS for inclusion in plots/stats. Default: 10")
    parser.add_argument("--output_dir", type=str, default="./analysis_results",
                        help="Output directory. Default: ./analysis_results")
    parser.add_argument("--as_country_path", type=str, default=None,
                        help="Path to AS-to-country mapping file (ASN org_name, country_code). "
                             "If not given, uses country field from asns.jsonl.")
    parser.add_argument("--min_as_per_country", type=int, default=3,
                        help="Minimum ASes per country for country-level aggregation. Default: 3")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    total_steps = 6 if args.as_country_path else 5

    # ── 1. Load predictions ──
    print("=" * 60)
    print(f"[1/{total_steps}] Loading prediction data")
    print("=" * 60)
    pred_df = load_predictions(args.predictions)

    categories = sorted(pred_df["predicted_class"].unique())
    if args.category:
        if args.category not in categories:
            print(f"  ERROR: category '{args.category}' not found in predictions. "
                  f"Available: {categories}")
            return
        primary_cat = args.category
    else:
        primary_cat = categories[0]
    print(f"  Primary analysis category: {primary_cat}")

    # ── 2. Determine AS rank path ──
    print("\n" + "=" * 60)
    print(f"[2/{total_steps}] Loading AS rank data")
    print("=" * 60)
    as_rank_path = args.as_rank_path
    if as_rank_path is None:
        # Try to infer from Config
        try:
            from core.config import Config
            cfg = Config()
            as_rank_path = cfg.as_rank_path
        except Exception:
            pass
    if as_rank_path is None or not os.path.exists(as_rank_path):
        print(f"  ERROR: AS rank file not found. Specify --as_rank_path.")
        print(f"  Attempted: {as_rank_path}")
        return
    rank_df = load_as_rank_raw(as_rank_path)

    # ── 2.5. Load country data (if specified) ──
    country_df_raw = None
    if args.as_country_path:
        if not os.path.exists(args.as_country_path):
            print(f"  WARNING: AS country file not found at {args.as_country_path}, "
                  f"falling back to asns.jsonl country field.")
        else:
            step_label = f"2.5/{total_steps}" if total_steps > 5 else ""
            print("\n" + "=" * 60)
            print(f"[{step_label}] Loading country mapping data")
            print("=" * 60)
            country_df_raw = load_as_country(args.as_country_path)

    # ── 3. Build AS statistics ──
    print("\n" + "=" * 60)
    print(f"[{3 if total_steps == 5 else 3}/{total_steps}] Computing per-AS statistics")
    print("=" * 60)
    as_stats = build_as_stats(pred_df)

    # Save raw per-AS stats (before filtering)
    as_stats.to_csv(os.path.join(output_dir, "per_as_stats_all.csv"), index=False)
    print(f"  Saved per_as_stats_all.csv ({len(as_stats)} ASes, no filter)")

    # Merge with rank data
    merged = merge_with_rank(as_stats, rank_df)
    merged.to_csv(os.path.join(output_dir, "per_as_stats_with_rank_all.csv"), index=False)

    # ── 3.5. Merge country data ──
    if country_df_raw is not None and len(country_df_raw) > 0:
        merged["asn_int"] = pd.to_numeric(merged["asn"], errors="coerce")
        merged = merged.merge(country_df_raw[["asn", "country_code", "country_org"]],
                              left_on="asn_int", right_on="asn", how="left",
                              suffixes=("", "_ext"))
        # Fill missing country_code with the one from asns.jsonl
        if "country" in merged.columns:
            merged["country_code"] = merged["country_code"].fillna(merged["country"])
        matched_cc = merged["country_code"].notna().sum()
        print(f"  Country data merged: {matched_cc}/{len(merged)} ASes have country info "
              f"({100*matched_cc/max(len(merged),1):.1f}%)")
    elif "country" in merged.columns:
        merged["country_code"] = merged["country"]
        print(f"  Using country field from asns.jsonl: "
              f"{merged['country_code'].notna().sum()} ASes mapped")

    # ── 4. Filter and analyse ──
    print("\n" + "=" * 60)
    step4 = 4 if total_steps == 5 else 4
    print(f"[{step4}/{total_steps}] Filtering (min {args.min_communities} communities per AS) and analysing")
    print("=" * 60)
    filtered = merged[merged["total"] >= args.min_communities].copy()
    n_filtered = len(filtered)
    n_comm_filtered = int(filtered["total"].sum())
    print(f"  After filter: {n_filtered} ASes, {n_comm_filtered:,} communities "
          f"({100*n_comm_filtered/max(merged['total'].sum(), 1):.1f}% of total)")

    if n_filtered == 0:
        print(f"  ERROR: No ASes with ≥{args.min_communities} communities. Lower --min_communities.")
        return

    # Save filtered data
    filtered.to_csv(os.path.join(output_dir, "per_as_stats_filtered.csv"), index=False)

    # Country-level statistics
    country_stats = None
    if "country_code" in filtered.columns:
        country_stats = build_country_stats(filtered, primary_cat,
                                            min_as_per_country=args.min_as_per_country,
                                            min_communities=args.min_communities)
        if len(country_stats) > 0:
            country_stats.to_csv(os.path.join(output_dir, "per_country_stats.csv"), index=False)
            print(f"  Saved per_country_stats.csv ({len(country_stats)} countries)")

    # Statistics
    stats_dict = generate_statistics(filtered, primary_cat)
    print_report(filtered, primary_cat, args.min_communities,
                 country_df=country_stats, min_as_per_country=args.min_as_per_country)

    # ── 5. Plots ──
    print("\n" + "=" * 60)
    step5 = 5 if total_steps == 5 else 5
    print(f"[{step5}/{total_steps}] Generating AS-level plots")
    print("=" * 60)
    plot_rank_vs_ratio(filtered, primary_cat, output_dir)
    plot_binned_analysis(filtered, primary_cat, output_dir)
    plot_entropy_analysis(filtered, output_dir)
    plot_summary_figure(filtered, primary_cat, output_dir)

    # Also plot for other categories (secondary)
    for cat in categories:
        if cat == primary_cat:
            continue
        sub = filtered.dropna(subset=["rank", f"{cat}_ratio"])
        if len(sub) > 0:
            plot_rank_vs_ratio(sub, cat, output_dir)

    # ── 6. Country-level plots ──
    if country_stats is not None and len(country_stats) >= 3:
        print("\n" + "=" * 60)
        print(f"[{6 if total_steps == 6 else 'extra'}/{total_steps}] Generating country-level plots")
        print("=" * 60)
        plot_country_bar(country_stats, primary_cat, output_dir)
        plot_rank_country_heatmap(filtered, primary_cat, output_dir,
                                  min_as_per_country=args.min_as_per_country)
        plot_country_scatter(country_stats, primary_cat, output_dir)

        # Per-country per-rank-bin pivot table
        if "rank" in filtered.columns:
            filtered_tmp = filtered.dropna(subset=["rank"]).copy()
            filtered_tmp["rank_bin"] = filtered_tmp["rank"].apply(assign_rank_bin)
            pivot_country_rank = filtered_tmp.groupby(
                ["country_code", "rank_bin"]
            )[f"{primary_cat}_ratio"].agg(["mean", "std", "count"]).reset_index()
            pivot_country_rank.to_csv(
                os.path.join(output_dir, "per_country_per_rank_bin.csv"), index=False
            )
            print(f"  Saved per_country_per_rank_bin.csv")

    # ── Save final statistics JSON ──
    stats_dict["input_predictions"] = os.path.abspath(args.predictions)
    stats_dict["input_as_rank"] = os.path.abspath(as_rank_path)
    if args.as_country_path:
        stats_dict["input_as_country"] = os.path.abspath(args.as_country_path)
    stats_dict["min_communities_threshold"] = args.min_communities
    stats_dict["min_as_per_country"] = args.min_as_per_country
    stats_dict["n_as_filtered"] = n_filtered
    stats_dict["n_communities_filtered"] = n_comm_filtered
    stats_dict["primary_category"] = primary_cat
    stats_dict["categories"] = categories
    if country_stats is not None and len(country_stats) > 0:
        stats_dict["n_countries"] = len(country_stats)
        stats_dict["country_mean_ratio"] = round(
            float(country_stats[f"mean_{primary_cat}_ratio"].mean()), 6
        )
    stats_dict["timestamp"] = timestamp

    stats_path = os.path.join(output_dir, "analysis_summary.json")
    with open(stats_path, "w") as f:
        json.dump(stats_dict, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  Saved analysis_summary.json")

    print(f"\nAll results saved to: {output_dir}")


if __name__ == "__main__":
    main()
