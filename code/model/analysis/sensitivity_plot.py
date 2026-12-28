"""
sensitivity_plot.py — Plot sensitivity sweeps (Nmax / Lmax / Omax / K) of the
hybrid BGP-community classifier.

The visual style follows the other scripts in ``analysis/`` (serif fonts, black
axes, 300 dpi export, tight bounding box, fixed qualitative palette).

Input format (one row per swept value, produced by the sensitivity runner)::

    <x_col>,accuracy_mean,accuracy_std,macro_f1_mean,...,ext_accuracy_mean,ext_accuracy_std,...

``<x_col>`` is auto-detected among ``Nmax``, ``Lmax``, ``Omax``, ``K`` (override
with ``--x-col``).

Examples
--------
Two sources, two external metrics, log2 x-axis, reference line at Nmax=32::

    python analysis/sensitivity_plot.py \
        --inputs "/data/sensitivity_Nmax_routeviews.csv:RouteViews" \
                 "/data/sensitivity_Nmax_riperis.csv:RIPE RIS" \
        --metrics ext_accuracy ext_macro_f1 \
        --metric-labels "ext_accuracy=Ext. accuracy;ext_macro_f1=Ext. macro-F1" \
        --vline 32 --errbars \
        --output figures/fig_sensitivity_nmax.pdf

Every metric contained in one file, linear axis::

    python analysis/sensitivity_plot.py --inputs sweep.csv --metrics all --x-scale linear

List what a file contains::

    python analysis/sensitivity_plot.py --inputs sweep.csv --list-metrics
"""

import argparse
import os
import sys
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

try:  # optional, matches the palette used by analysis/community_analysis.py
    import seaborn as sns
except Exception:  # pragma: no cover - seaborn is optional
    sns = None

# --------------------------------------------------------------------------- #
# Style — matches the "improved" academic look used in the downstream
# analysis scripts: bold serif labels/ticks, dashed grey grid, 300 dpi.
# --------------------------------------------------------------------------- #
BASE_LABEL_FS = 25   # axis labels
BASE_TICK_FS = 20    # tick labels
BASE_LEGEND_FS = 15  # legend text

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["DejaVu Serif", "Liberation Serif", "STIXGeneral"]
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["font.size"] = BASE_TICK_FS
plt.rcParams["mathtext.fontset"] = "stix"

plt.rcParams["axes.grid"] = False
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.facecolor"] = "white"

plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"
plt.rcParams["xtick.labelcolor"] = "black"
plt.rcParams["ytick.labelcolor"] = "black"
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["legend.edgecolor"] = "black"

plt.rcParams["axes.linewidth"] = 1.5
plt.rcParams["lines.linewidth"] = 2.5
plt.rcParams["lines.markersize"] = 10
plt.rcParams["axes.labelsize"] = BASE_LABEL_FS
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["xtick.labelsize"] = BASE_TICK_FS
plt.rcParams["ytick.labelsize"] = BASE_TICK_FS
plt.rcParams["legend.fontsize"] = BASE_LEGEND_FS

# x-axis labels in the notation used in the paper.
X_LABEL_MAP = {
    "Nmax": r"$N_{\max}$",
    "Lmax": r"$L_{\max}$",
    "Omax": r"$O_{\max}$",
    "K": r"$K$",
    "Kmax": r"$K_{\max}$",
    "topk": r"$K$",
    "k": r"$K$",
}

KNOWN_X_COLS = ("Nmax", "Lmax", "Omax", "K", "Kmax", "topk", "k")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">")
LINESTYLES = ("-", "--", "-.", ":")

# Default human-readable names for the metrics used in the paper.
METRIC_DISPLAY = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "weighted_f1": "Weighted-F1",
    "roc_auc": "ROC-AUC",
    "best_val_f1": "Best val. F1",
    "ext_accuracy": "Ext. accuracy",
    "ext_macro_f1": "Ext. macro-F1",
    "ext_weighted_f1": "Ext. weighted-F1",
    "ext_roc_auc": "Ext. ROC-AUC",
    "int_action_f1": "Int. F1 (ACTION)",
    "int_info_f1": "Int. F1 (INFO)",
    "ext_action_f1": "Ext. F1 (ACTION)",
    "ext_info_f1": "Ext. F1 (INFO)",
}

# Curated metric subsets for ``--metrics all`` / ``--metrics ext`` / ``--metrics int``.
METRIC_GROUPS = {
    "ext": ["ext_accuracy", "ext_macro_f1", "ext_weighted_f1"],
    "ext_class": ["ext_action_f1", "ext_info_f1"],
    "int": ["accuracy", "macro_f1", "weighted_f1"],
    "int_class": ["int_action_f1", "int_info_f1"],
}


# --------------------------------------------------------------------------- #
# Palette helpers
# --------------------------------------------------------------------------- #
# Fixed qualitative palette shared with the other analysis figures so that the
# series colours stay consistent across the paper.
PALETTE = [
    "lightcoral",
    "lightblue",
    "lightgreen",
    "gold",
    "plum",
    "lightskyblue",
    "salmon",
    "mediumaquamarine",
    "khaki",
    "thistle",
]


def _palette(n: int) -> List[str]:
    """Distinct qualitative colours drawn from the shared fixed palette."""
    if n <= 0:
        return []
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


def _source_from_path(path: str) -> str:
    """Infer a readable source label from the file name."""
    stem = os.path.splitext(os.path.basename(path))[0]
    low = stem.lower()
    if "routeviews" in low:
        return "RouteViews"
    if "riperis" in low or "ripe" in low:
        return "RIPE RIS"
    return stem


def _parse_input_spec(spec: str) -> Tuple[str, str]:
    """Parse ``path`` or ``path:Label`` into ``(path, label)``."""
    if os.path.exists(spec):
        return spec, _source_from_path(spec)
    if ":" in spec:
        path, label = spec.rsplit(":", 1)
        if os.path.exists(path):
            return path, label.strip()
    return spec, _source_from_path(spec)


def _parse_label_map(text: Optional[str]) -> Dict[str, str]:
    """Parse ``k=v;k2=v2`` (commas also accepted) into a dict."""
    out: Dict[str, str] = {}
    if not text:
        return out
    for chunk in text.replace(",", ";").split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" in chunk:
            key, val = chunk.split("=", 1)
            out[key.strip()] = val.strip()
    return out


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def read_sweep(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"input file not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"input file is empty: {path}")
    return df


def detect_x_col(df: pd.DataFrame, override: Optional[str] = None) -> str:
    if override:
        if override not in df.columns:
            raise KeyError(f"x column {override!r} not in {list(df.columns)}")
        return override
    for cand in KNOWN_X_COLS:
        if cand in df.columns:
            return cand
    for col in df.columns:
        if not col.endswith(("_mean", "_std")):
            return col
    raise KeyError(f"cannot detect the swept parameter column in {list(df.columns)}")


def available_metrics(df: pd.DataFrame) -> List[str]:
    return [c[: -len("_mean")] for c in df.columns if c.endswith("_mean")]


def resolve_metrics(df: pd.DataFrame, requested: Sequence[str]) -> List[str]:
    """Expand group keywords and keep only metrics present in ``df``."""
    have = set(available_metrics(df))
    wanted: List[str] = []
    for item in requested:
        if item == "all":
            wanted.extend(available_metrics(df))
        elif item in METRIC_GROUPS:
            wanted.extend(METRIC_GROUPS[item])
        else:
            wanted.append(item)
    # de-duplicate while preserving order
    seen, out = set(), []
    for m in wanted:
        if m in seen:
            continue
        seen.add(m)
        out.append(m)
    missing = [m for m in out if m not in have]
    if missing:
        print(f"  [warn] metrics not present, skipped: {', '.join(missing)}", file=sys.stderr)
    return [m for m in out if m in have]


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def plot_sensitivity(
    inputs: Sequence[Tuple[str, str]],
    metrics: Sequence[str],
    output: str,
    x_col: Optional[str] = None,
    metric_labels: Optional[Dict[str, str]] = None,
    x_scale: str = "log2",
    ylim: Optional[Tuple[float, float]] = None,
    show_std: bool = False,
    marker: bool = True,
    grid: bool = True,
    vline: Optional[float] = None,
    vline_label: Optional[str] = None,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 6.5),
    legend_ncol: int = 1,
    legend_loc: str = "best",
    color_by: str = "series",
    font_scale: float = 1.0,
    legend_outside: Optional[bool] = None,
) -> List[str]:
    """Draw the sensitivity curves and write the figure.

    Returns the list of files written.
    """
    metric_labels = metric_labels or {}
    label_fs = BASE_LABEL_FS * font_scale
    tick_fs = BASE_TICK_FS * font_scale
    legend_fs = BASE_LEGEND_FS * font_scale
    # NOTE: a plain rc_context() (not plt.style.context("default")) is used here,
    # because the "default" style sheet would reset the global rcParams defined
    # above (300 dpi, 2.5 pt lines, serif fonts, tight bbox, ...).
    style = plt.rc_context()

    with style:
        fig, ax = plt.subplots(figsize=figsize)

        series = []  # (source_label, metric, x, mean, std)
        used_x = None
        seen_x_cols: List[str] = []
        for path, source in inputs:
            df = read_sweep(path)
            xcol = detect_x_col(df, x_col)
            used_x = used_x or xcol
            if xcol not in seen_x_cols:
                seen_x_cols.append(xcol)
            for metric in metrics:
                col_mean = f"{metric}_mean"
                if col_mean not in df.columns:
                    print(f"  [warn] {source}: no column {col_mean}, skipped", file=sys.stderr)
                    continue
                col_std = f"{metric}_std"
                sub = df[[xcol, col_mean] + ([col_std] if col_std in df.columns else [])]
                sub = sub.dropna(subset=[col_mean]).sort_values(xcol)
                if sub.empty:
                    continue
                std = (
                    sub[col_std].fillna(0.0).to_numpy()
                    if show_std and col_std in sub.columns
                    else None
                )
                series.append(
                    (source, metric, sub[xcol].to_numpy(dtype=float), sub[col_mean].to_numpy(dtype=float), std)
                )

        if not series:
            raise RuntimeError("nothing to plot: no requested metric found in the inputs")

        # ---- colours ------------------------------------------------------ #
        sources = list(dict.fromkeys(s for s, *_ in series))
        ms = list(dict.fromkeys(m for _, m, *_ in series))
        if color_by == "metric":
            color_of = {m: c for m, c in zip(ms, _palette(len(ms)))}
        elif color_by == "source":
            color_of = {s: c for s, c in zip(sources, _palette(len(sources)))}
        else:  # one distinct colour per (source, metric) series
            color_of = {
                (s, m): c for (s, m), c in zip([(s, m) for s, m, *_ in series], _palette(len(series)))
            }

        marker_of = {s: MARKERS[i % len(MARKERS)] for i, s in enumerate(sources)}
        ls_of = {m: LINESTYLES[i % len(LINESTYLES)] for i, m in enumerate(ms)}

        for i, (source, metric, xs, mean, std) in enumerate(series):
            if color_by == "metric":
                color = color_of[metric]
            elif color_by == "source":
                color = color_of[source]
            else:
                color = color_of[(source, metric)]

            disp = metric_labels.get(metric, METRIC_DISPLAY.get(metric, metric))
            # When the y-axis already names the metric (single metric), drop it
            # from the legend and keep only the source name.
            if len(ms) == 1:
                label = source
            elif len(sources) == 1:
                label = disp
            else:
                label = f"{disp} ({source})"
            mk = marker_of[source] if marker else None

            if std is not None:
                ax.errorbar(
                    xs,
                    mean,
                    yerr=std,
                    color=color,
                    linestyle=ls_of[metric] if len(ms) > 1 else "-",
                    marker=mk,
                    markerfacecolor=color,
                    capsize=4,
                    capthick=2.0,
                    elinewidth=2.5,
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    label=label,
                    zorder=3 + i,
                )
            else:
                ax.plot(
                    xs,
                    mean,
                    color=color,
                    linestyle=ls_of[metric] if len(ms) > 1 else "-",
                    marker=mk,
                    markeredgecolor="black",
                    markeredgewidth=0.8,
                    label=label,
                    zorder=3 + i,
                )

        # ---- axes --------------------------------------------------------- #
        if x_scale in ("log2", "log", "symlog"):
            ax.set_xscale("log", base=2 if x_scale == "log2" else 10)
            ax.xaxis.set_minor_locator(mticker.NullLocator())

        all_x = np.unique(np.concatenate([s[2] for s in series]))
        if len(all_x) <= 16:
            ax.set_xticks(all_x)
            ax.set_xticklabels([f"{v:g}" for v in all_x])

        if ylim is not None:
            ax.set_ylim(*ylim)

        # x-axis label (parameter notation, as used in the paper)
        if xlabel is not None:
            xlab = xlabel
        elif len(seen_x_cols) == 1:
            xlab = X_LABEL_MAP.get(used_x, used_x)
        else:
            print(
                "  [warn] inputs sweep different parameters "
                f"({', '.join(seen_x_cols)}); using a generic x-axis label",
                file=sys.stderr,
            )
            xlab = "Swept parameter"
        ax.set_xlabel(xlab, fontsize=label_fs, fontweight="bold", fontfamily="serif", labelpad=8)

        # y-axis label
        if ylabel is not None:
            ylab = ylabel
        elif len(ms) == 1:
            ylab = metric_labels.get(ms[0], METRIC_DISPLAY.get(ms[0], ms[0]))
        else:
            ylab = "Score"
        ax.set_ylabel(ylab, fontsize=label_fs, fontweight="bold", fontfamily="serif", labelpad=8)

        if title:
            ax.set_title(title, fontsize=label_fs, fontweight="bold", fontfamily="serif", pad=14)

        # large, bold tick labels
        ax.tick_params(axis="both", which="major", labelsize=tick_fs, width=1.5, length=6)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontfamily("serif")
            lbl.set_fontweight("bold")

        if grid:
            ax.grid(
                True,
                axis="y",
                which="major",
                color="gray",
                linestyle="--",
                linewidth=0.8,
                alpha=0.5,
                zorder=0,
            )
            ax.grid(False, axis="x")
            ax.set_axisbelow(True)

        if vline is not None:
            ax.axvline(
                vline,
                color="0.35",
                linestyle="--",
                linewidth=2.0,
                zorder=1,
                label=vline_label or f"default setting ({xlab} = {vline:g})",
            )

        n_entries = len(series) + (1 if vline is not None else 0)
        outside = legend_outside if legend_outside is not None else (n_entries > 4)
        legend_kw = dict(
            fontsize=legend_fs,
            frameon=True,
            fancybox=False,
            shadow=True,
            edgecolor="black",
            facecolor="white",
            framealpha=1.0,
            handlelength=1.6,
            handletextpad=0.6,
            borderpad=0.7,
            labelspacing=0.4,
            columnspacing=1.0,
        )
        if outside:
            # Reserve a band at the bottom of the figure for the legend so that
            # the (large, bold) entries are never clipped.
            handles, labels = ax.get_legend_handles_labels()
            leg = fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.01),
                ncol=legend_ncol,
                **legend_kw,
            )
            fig.tight_layout(rect=(0.0, 0.24, 1.0, 1.0))
        else:
            leg = ax.legend(loc=legend_loc, ncol=legend_ncol, **legend_kw)
        for text in leg.get_texts():
            text.set_fontfamily("serif")
            text.set_fontweight("bold")

        # ---- export ------------------------------------------------------- #
        written: List[str] = []
        stem, ext = os.path.splitext(output)
        if ext.lower() in (".png", ".pdf", ".svg", ".eps"):
            targets = [output]
        else:
            os.makedirs(output, exist_ok=True)
            base = f"{used_x}_" + "-".join(metrics[:3]) if metrics else used_x
            targets = [os.path.join(output, f"{base}.pdf"), os.path.join(output, f"{base}.png")]

        for target in targets:
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            fig.savefig(target)
            written.append(target)
            print(f"  saved: {target}")

        plt.close(fig)

    return written


def plot_panels(
    inputs: Sequence[Tuple[str, str]],
    metrics: Sequence[str],
    output: str,
    panel_titles: Optional[Sequence[str]] = None,
    metric_labels: Optional[Dict[str, str]] = None,
    x_scale: str = "log2",
    ylim: Optional[Tuple[float, float]] = None,
    show_std: bool = True,
    marker: bool = True,
    grid: bool = True,
    vline: Optional[float] = None,
    figsize: Tuple[float, float] = (7.4, 3.1),
    legend_ncol: int = 1,
    font_scale: float = 1.0,
    ylabel: Optional[str] = None,
) -> List[str]:
    """Draw one panel per swept parameter, side by side, sharing one legend.

    Inputs are grouped by their swept-parameter column, so ``--inputs`` may mix
    several sources per parameter: e.g. the $N_{\\max}$ sweep for RouteViews and
    RIPE RIS followed by the $L_{\\max}$ sweep for the same two sources yields a
    two-panel figure. Colours encode metrics, markers encode sources.
    """
    metric_labels = metric_labels or {}
    label_fs = BASE_LABEL_FS * font_scale
    tick_fs = BASE_TICK_FS * font_scale
    legend_fs = BASE_LEGEND_FS * font_scale

    # group the inputs by swept parameter, preserving the order of appearance
    groups: "OrderedDict[str, List[Tuple[str, str]]]" = OrderedDict()
    for path, source in inputs:
        xcol = detect_x_col(read_sweep(path))
        groups.setdefault(xcol, []).append((path, source))
    if len(groups) > 3:
        raise ValueError("at most three swept parameters can be shown side by side")

    sources = list(dict.fromkeys(s for _, s in inputs))
    color_of = {m: c for m, c in zip(metrics, _palette(len(metrics)))}
    marker_of = {s: MARKERS[i % len(MARKERS)] for i, s in enumerate(sources)}

    with plt.rc_context():
        fig, axes = plt.subplots(1, len(groups), figsize=figsize, sharey=True)
        if len(groups) == 1:
            axes = [axes]

        for k, (xcol, members) in enumerate(groups.items()):
            ax = axes[k]
            xs_seen = []
            for path, source in members:
                df = read_sweep(path)
                for metric in metrics:
                    col_mean, col_std = f"{metric}_mean", f"{metric}_std"
                    if col_mean not in df.columns:
                        print(f"  [warn] {source}: no column {col_mean}, skipped", file=sys.stderr)
                        continue
                    cols = [xcol, col_mean] + ([col_std] if col_std in df.columns else [])
                    sub = df[cols].dropna(subset=[col_mean]).sort_values(xcol)
                    if sub.empty:
                        continue
                    xs = sub[xcol].to_numpy(dtype=float)
                    mean = sub[col_mean].to_numpy(dtype=float)
                    xs_seen.append(xs)

                    disp = metric_labels.get(metric, METRIC_DISPLAY.get(metric, metric))
                    if len(metrics) == 1:
                        label = source
                    elif len(sources) > 1:
                        label = f"{disp} ({source})"
                    else:
                        label = disp
                    mk = marker_of[source] if marker else None
                    draw_kw = dict(
                        color=color_of[metric],
                        marker=mk,
                        markerfacecolor=color_of[metric],
                        markeredgecolor="black",
                        markeredgewidth=0.8,
                        linewidth=2.0,
                        label=label,
                        zorder=3,
                    )
                    if show_std and col_std in sub.columns:
                        ax.errorbar(xs, mean, yerr=sub[col_std].fillna(0.0).to_numpy(),
                                    capsize=4, capthick=2.0, elinewidth=2.5, **draw_kw)
                    else:
                        ax.plot(xs, mean, **draw_kw)

            if x_scale in ("log2", "log"):
                ax.set_xscale("log", base=2 if x_scale == "log2" else 10)
                ax.xaxis.set_minor_locator(mticker.NullLocator())
            if xs_seen:
                ux = np.unique(np.concatenate(xs_seen))
                if len(ux) <= 16:
                    ax.set_xticks(ux)
                    ax.set_xticklabels([f"{v:g}" for v in ux])

            if ylim is not None:
                ax.set_ylim(*ylim)
            ax.set_xlabel(X_LABEL_MAP.get(xcol, xcol), fontsize=label_fs,
                          fontweight="bold", fontfamily="serif", labelpad=6)
            if k == 0:
                if ylabel is not None:
                    ylab = ylabel
                elif len(metrics) == 1:
                    ylab = metric_labels.get(metrics[0], METRIC_DISPLAY.get(metrics[0], metrics[0]))
                else:
                    ylab = "Score"
                ax.set_ylabel(ylab, fontsize=label_fs, fontweight="bold",
                              fontfamily="serif", labelpad=6)

            ax.tick_params(axis="both", which="major", labelsize=tick_fs, width=1.5, length=5)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontfamily("serif")
                lbl.set_fontweight("bold")

            if grid:
                ax.grid(True, axis="y", which="major", color="gray", linestyle="--",
                        linewidth=0.8, alpha=0.5, zorder=0)
                ax.grid(False, axis="x")
                ax.set_axisbelow(True)

            if vline is not None:
                ax.axvline(vline, color="0.35", linestyle="--", linewidth=2.0, zorder=1)

            if panel_titles and k < len(panel_titles) and panel_titles[k]:
                ax.set_title(panel_titles[k], fontsize=label_fs * 0.9, fontweight="bold",
                             fontfamily="serif", pad=8)

        # ---- shared legend (below the two panels) -------------------------- #
        handles, labels = axes[0].get_legend_handles_labels()
        seen = set()
        uniq = [(h, l) for h, l in zip(handles, labels) if not (l in seen or seen.add(l))]
        handles, labels = [h for h, _ in uniq], [l for _, l in uniq]
        if vline is not None:
            handles.append(plt.Line2D([0], [0], color="0.35", linestyle="--", linewidth=2.0))
            first_xcol = next(iter(groups))
            labels.append(f"default setting ({X_LABEL_MAP.get(first_xcol, first_xcol)} = {vline:g})")
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=legend_ncol,
            fontsize=legend_fs,
            frameon=True,
            fancybox=False,
            shadow=True,
            edgecolor="black",
            facecolor="white",
            framealpha=1.0,
            handlelength=1.6,
            handletextpad=0.6,
            borderpad=0.7,
            labelspacing=0.4,
            columnspacing=1.0,
        )
        for text in leg.get_texts():
            text.set_fontfamily("serif")
            text.set_fontweight("bold")

        fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))

        # ---- export -------------------------------------------------------- #
        written: List[str] = []
        stem, ext = os.path.splitext(output)
        if ext.lower() in (".png", ".pdf", ".svg", ".eps"):
            targets = [output]
        else:
            os.makedirs(output, exist_ok=True)
            base = "sensitivity_panels"
            targets = [os.path.join(output, f"{base}.pdf"), os.path.join(output, f"{base}.png")]
        for target in targets:
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            fig.savefig(target)
            written.append(target)
            print(f"  saved: {target}")
        plt.close(fig)

    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plot sensitivity sweeps (Nmax/Lmax/Omax/K) of the hybrid classifier.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        metavar="CSV[:LABEL]",
        help="one or more sweep CSVs; append ':Label' to name the source",
    )
    p.add_argument(
        "--metrics",
        nargs="+",
        default=["ext_accuracy", "ext_macro_f1"],
        metavar="METRIC",
        help="metric base names without the _mean/_std suffix; "
        "also accepts 'all', or the groups " + ", ".join(f"'{g}'" for g in METRIC_GROUPS),
    )
    p.add_argument("--metric-labels", default=None, help="display names, e.g. 'ext_accuracy=Ext. accuracy;ext_macro_f1=Ext. macro-F1'")
    p.add_argument("--output", default="sensitivity", help="output file (.pdf/.png/.svg) or directory")
    p.add_argument("--layout", choices=["single", "panels"], default="single",
                   help="'panels' merges exactly two inputs into a 1x2 figure with a shared legend")
    p.add_argument("--panel-titles", default=None,
                   help="panel titles for --layout panels, separated by ';' (e.g. '$N_{max}$;$L_{max}$')")
    p.add_argument("--x-col", default=None, help="swept-parameter column (auto-detected by default)")
    p.add_argument("--x-scale", choices=["log2", "log", "linear"], default="log2", help="x-axis scale")
    p.add_argument("--ylim", nargs=2, type=float, default=None, metavar=("LO", "HI"), help="y-axis limits (auto-scaled when omitted)")
    p.add_argument("--errbars", action="store_true", help="draw +/- one std as error bars")
    p.add_argument("--no-marker", action="store_true", help="draw lines without markers")
    p.add_argument("--no-grid", dest="grid", action="store_false", help="hide the dashed horizontal grid")
    p.add_argument("--font-scale", type=float, default=1.0,
                   help="multiply all font sizes (defaults: axis labels 25, ticks 20, legend 18)")
    p.add_argument("--vline", type=float, default=None, help="vertical reference line (e.g. the default Nmax=32)")
    p.add_argument("--vline-label", default=None, help="legend label for --vline")
    p.add_argument("--color-by", choices=["series", "metric", "source"], default="series",
                   help="what each colour encodes ('series' = one colour per source+metric pair)")
    p.add_argument("--title", default=None)
    p.add_argument("--xlabel", default=None)
    p.add_argument("--ylabel", default=None)
    p.add_argument("--figsize", nargs=2, type=float, default=(10.0, 6.5), metavar=("W", "H"))
    p.add_argument("--legend-ncol", type=int, default=1)
    p.add_argument("--legend-loc", default="best")
    p.add_argument("--legend-outside", dest="legend_outside", action="store_true", default=None,
                   help="force the legend below the axes (auto-enabled above 4 entries)")
    p.add_argument("--legend-inside", dest="legend_outside", action="store_false",
                   help="force the legend inside the axes")
    p.add_argument("--list-metrics", action="store_true", help="print the metrics available in each input and exit")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = [_parse_input_spec(s) for s in args.inputs]

    if args.list_metrics:
        for path, label in inputs:
            df = read_sweep(path)
            xcol = detect_x_col(df, args.x_col)
            print(f"{label}  ({path})")
            print(f"  swept parameter : {xcol}  values={sorted(df[xcol].unique().tolist())}")
            print(f"  metrics         : {', '.join(available_metrics(df))}")
        return 0

    # Resolve metrics against the union of all inputs, so a metric missing from
    # one file simply drops that series instead of failing the whole plot.
    probe = read_sweep(inputs[0][0])
    metrics = resolve_metrics(probe, args.metrics)
    if not metrics:
        print("error: none of the requested metrics exist in the inputs", file=sys.stderr)
        return 2

    if args.layout == "panels":
        plot_panels(
            inputs=inputs,
            metrics=metrics,
            output=args.output,
            panel_titles=(
                [t.strip() for t in args.panel_titles.split(";")] if args.panel_titles else None
            ),
            metric_labels=_parse_label_map(args.metric_labels),
            x_scale=args.x_scale,
            ylim=tuple(args.ylim) if args.ylim else None,
            show_std=args.errbars,
            marker=not args.no_marker,
            grid=args.grid,
            vline=args.vline,
            figsize=tuple(args.figsize),
            legend_ncol=args.legend_ncol,
            font_scale=args.font_scale,
            ylabel=args.ylabel,
        )
        return 0

    plot_sensitivity(
        inputs=inputs,
        metrics=metrics,
        output=args.output,
        x_col=args.x_col,
        metric_labels=_parse_label_map(args.metric_labels),
        x_scale=args.x_scale,
        ylim=tuple(args.ylim) if args.ylim else None,
        show_std=args.errbars,
        marker=not args.no_marker,
        grid=args.grid,
        vline=args.vline,
        vline_label=args.vline_label,
        title=args.title,
        xlabel=args.xlabel,
        ylabel=args.ylabel,
        figsize=tuple(args.figsize),
        legend_ncol=args.legend_ncol,
        legend_loc=args.legend_loc,
        color_by=args.color_by,
        font_scale=args.font_scale,
        legend_outside=args.legend_outside,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
