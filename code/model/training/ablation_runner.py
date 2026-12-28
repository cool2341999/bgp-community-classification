"""
ablation_runner.py — Ablation study for Hybrid Community Model.
Updated with required variants from Table 1 and 2.
Now also logs external test metrics.
"""

import sys, os
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from core.config import Config
from training.main import run_single_experiment

plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Ablation variants organized by group:
#   baseline:     Full model for comparison (uses Config defaults)
#   branch:       Enable/disable global and pairwise branches
#   features:     Zero out AS structural features, relations, or path quality
#   rel_bias:     Relation bias injection modes (none, per-head, global)
#   pooling:      Attention vs. mean pooling at sequence and path levels
#   transformer:  Vary layer count and head count
#   sampling:     Random, top-k (longest), and high-diversity (default) path sampling
#   loss:         Focal loss vs. cross-entropy
#   reg:          Dropout and path dropout rate variations
#   pairwise:     Gating configuration and pairwise top-k values
#   reference:    Hand-tuned optimal configuration
ABLATION_VARIANTS = [
    # Baseline
    {"name": "Full_Model", "group": "baseline", "config": {
        "use_global_diff": True, "use_pairwise_branch": True, "use_gating": True}},

    # Branch Combinations
    {"name": "Global_Only", "group": "branch", "config": {
        "use_global_diff": True, "use_pairwise_branch": False}},
    {"name": "Pairwise_Only", "group": "branch", "config": {
        "use_global_diff": False, "use_pairwise_branch": True}},

    # Feature ablation
    {"name": "wo_AS_Struct", "group": "features", "config": {"ablate_as_struct": True}},
    {"name": "wo_AS_Rank", "group": "features", "config": {"ablate_as_rank": True}},
    {"name": "wo_Relation", "group": "features", "config": {"ablate_relation": True}},
    {"name": "wo_PathQuality", "group": "features", "config": {"ablate_path_quality": True}},

    # Relation bias
    {"name": "no_rel_bias", "group": "rel_bias", "config": {"use_rel_bias": False}},
    {"name": "no_per_head_bias", "group": "rel_bias", "config": {"use_per_head_rel_bias": False}},
    {"name": "global_rel_bias", "group": "rel_bias", "config": {"use_global_rel_bias": True, "use_per_head_rel_bias": False}},

    # Pooling
    {"name": "mean_seq_pooling", "group": "pooling", "config": {"use_seq_attn": False}},
    {"name": "mean_path_pooling", "group": "pooling", "config": {"use_path_attn": False}},

    # Transformer
    {"name": "layers_2", "group": "transformer", "config": {"transformer_layers": 2}},
    {"name": "heads_4", "group": "transformer", "config": {"num_heads": 4}},

    # Sampling
    {"name": "random_sampling", "group": "sampling", "config": {"use_random_sampling": True}},
    {"name": "topk_sampling", "group": "sampling", "config": {"use_topk_sampling": True}},

    # Loss
    {"name": "CE_loss", "group": "loss", "config": {"use_focal_loss": False}},

    # Regularization
    {"name": "no_path_dropout", "group": "reg", "config": {"path_dropout_rate": 0.0}},
    {"name": "path_dropout_0.4", "group": "reg", "config": {"path_dropout_rate": 0.4}},
    {"name": "no_classifier_dropout", "group": "reg", "config": {"dropout_rate": 0.0}},

    # Fusion & Gating
    {"name": "no_gating_fixed_0.5", "group": "pairwise", "config": {
        "use_gating": False, "gate_fixed_alpha": 0.5}},
    {"name": "fixed_alpha_0.3", "group": "pairwise", "config": {
        "use_gating": False, "gate_fixed_alpha": 0.3}},
    {"name": "fixed_alpha_0.7", "group": "pairwise", "config": {
        "use_gating": False, "gate_fixed_alpha": 0.7}},
    {"name": "fixed_alpha_1.0", "group": "pairwise", "config": {
        "use_gating": False, "gate_fixed_alpha": 1.0}},
    {"name": "pairwise_top_k_4", "group": "pairwise", "config": {"pairwise_top_k": 4}},
    {"name": "pairwise_top_k_16", "group": "pairwise", "config": {"pairwise_top_k": 16}},

    # Reference (optimal)
    {"name": "Full_Optimal", "group": "reference", "config": {
        "transformer_layers": 2, "num_heads": 4, "use_global_rel_bias": True,
        "dropout_rate": 0.2, "path_dropout_rate": 0.1, "use_focal_loss": True,
        "use_global_diff": True, "use_pairwise_branch": True, "pairwise_top_k": 8
    }},
]

GROUP_PLOT_CONFIG = {
    "baseline":    {"color": "#808080", "title": "Baseline"},
    "branch":      {"color": "#D62728", "title": "Branch Combination"},
    "features":    {"color": "#4472C4", "title": "Feature Ablation"},
    "rel_bias":    {"color": "#70AD47", "title": "Relation Bias"},
    "pooling":     {"color": "#ED7D31", "title": "Pooling Strategy"},
    "transformer": {"color": "#E67E22", "title": "Transformer Structure"},
    "sampling":    {"color": "#5B9BD5", "title": "Path Sampling"},
    "loss":        {"color": "#C0392B", "title": "Loss Function"},
    "reg":         {"color": "#F39C12", "title": "Regularization"},
    "pairwise":    {"color": "#1ABC9C", "title": "Pairwise & Gating"},
    "reference":   {"color": "#2C3E50", "title": "Reference"},
}


def _run_variant(variant):
    cfg = Config()
    cfg.experiment_name = variant["name"]
    for k, v in variant["config"].items():
        setattr(cfg, k, v)
    try:
        metrics = run_single_experiment(cfg)
        metrics["variant"] = variant["name"]
        metrics["group"] = variant["group"]
        return metrics
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"variant": variant["name"], "group": variant["group"],
                "accuracy": 0.0, "macro_f1": 0.0, "best_val_f1": 0.0,
                "ext_accuracy": 0.0, "ext_macro_f1": 0.0, "error": str(e)}


def run_ablation_study(groups=None, dry_run=False):
    os.makedirs(Config.ablation_save_path, exist_ok=True)
    os.makedirs(Config.plot_save_path, exist_ok=True)
    variants = [v for v in ABLATION_VARIANTS if groups is None or v["group"] in groups]
    print("=" * 60)
    print(f"  ABLATION STUDY — {len(variants)} variants")
    if groups:
        print(f"  Groups: {groups}")
    print("=" * 60)

    if dry_run:
        for v in variants:
            print(f"  [{v['group']:15s}] {v['name']}")
            if v["config"]:
                for k, val in v["config"].items():
                    print(f"               {k} = {val}")
        return pd.DataFrame()

    results = []
    for idx, variant in enumerate(tqdm(variants, desc="Ablation")):
        print(f"\n{'─'*60}")
        print(f"  [{idx+1}/{len(variants)}] {variant['name']}  (group: {variant['group']})")
        metrics = _run_variant(variant)
        results.append(metrics)
        save_path = os.path.join(Config.ablation_save_path, f"{variant['name']}_result.json")
        with open(save_path, "w") as f:
            json.dump(metrics, f, indent=2)
        status = "✓" if "error" not in metrics else "✗"
        print(f"  {status} int_acc={metrics.get('accuracy',0):.4f} ext_acc={metrics.get('ext_accuracy',0):.4f}")
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(Config.ablation_save_path, "ablation_all_results.csv"), index=False)
    _generate_plots(df)
    return df


def _generate_plots(df):
    if df.empty:
        return
    df_ok = df[~df.get("error", pd.Series(dtype=str)).notna()] if "error" in df.columns else df
    baseline = df_ok[df_ok["variant"] == "Full_Model"]
    baseline_f1 = baseline["macro_f1"].values[0] if not baseline.empty else None

    for group, cfg_plot in GROUP_PLOT_CONFIG.items():
        gdf = df_ok[df_ok["group"] == group]
        if gdf.empty:
            continue
        if baseline_f1 is not None:
            plot_df = pd.concat([baseline, gdf]).drop_duplicates("variant")
        else:
            plot_df = gdf
        fig, ax = plt.subplots(figsize=(max(6, len(plot_df)*1.2), 5))
        bars = ax.bar(plot_df["variant"], plot_df["macro_f1"], color=cfg_plot["color"], alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=9)
        if baseline_f1:
            ax.axhline(y=baseline_f1, color="red", linestyle="--", label=f"Full_Model ({baseline_f1:.4f})")
            ax.legend()
        ax.set_ylabel("Internal Macro F1")
        ax.set_title(cfg_plot["title"])
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(Config.plot_save_path, f"ablation_{group}.png"), dpi=300)
        plt.close()
    _generate_overview_plot(df_ok, baseline_f1)


def _generate_overview_plot(df, baseline_f1):
    order = ["Full_Model"] + [v["name"] for v in ABLATION_VARIANTS if v["name"] != "Full_Model"]
    df_sorted = df.set_index("variant").reindex([r for r in order if r in df["variant"].values]).reset_index()
    if df_sorted.empty:
        return
    colors = [GROUP_PLOT_CONFIG.get(row["group"], {}).get("color", "#888") for _, row in df_sorted.iterrows()]
    fig, ax = plt.subplots(figsize=(max(14, len(df_sorted)*0.55), 6))
    ax.bar(df_sorted["variant"], df_sorted["macro_f1"], color=colors, alpha=0.85)
    if baseline_f1:
        ax.axhline(y=baseline_f1, color="red", linestyle="--", label=f"Full_Model ({baseline_f1:.4f})")
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=v["color"], label=k) for k, v in GROUP_PLOT_CONFIG.items()]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)
    ax.set_ylabel("Internal Macro F1")
    ax.set_title("Ablation Study Overview")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(Config.plot_save_path, "ablation_overview.png"), dpi=300)
    plt.close()


def print_summary(df):
    if df.empty:
        return
    df_ok = df[~df.get("error", pd.Series(dtype=str)).notna()] if "error" in df.columns else df
    baseline = df_ok[df_ok["variant"] == "Full_Model"]
    baseline_f1 = baseline["macro_f1"].values[0] if not baseline.empty else None
    print("\n" + "=" * 60)
    print("  ABLATION SUMMARY")
    if baseline_f1:
        print(f"  Baseline (Internal) Full_Model macro F1: {baseline_f1:.4f}")
    best = df_ok.loc[df_ok["macro_f1"].idxmax()]
    print(f"  Best internal variant: {best['variant']} ({best['macro_f1']:.4f})")
    best_ext = df_ok.loc[df_ok["ext_macro_f1"].idxmax()]
    print(f"  Best external variant: {best_ext['variant']} ({best_ext['ext_macro_f1']:.4f})")
    if baseline_f1:
        df_ok = df_ok.copy()
        df_ok["delta"] = df_ok["macro_f1"] - baseline_f1
        for _, row in df_ok.sort_values("delta", ascending=False).iterrows():
            sign = "↑" if row["delta"] > 1e-4 else ("↓" if row["delta"] < -1e-4 else "=")
            print(f"    {row['variant']:30s} {row['group']:12s} int_f1={row['macro_f1']:.4f} {sign}{abs(row['delta']):.4f}  ext_f1={row['ext_macro_f1']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    df = run_ablation_study(groups=args.groups, dry_run=args.dry_run)
    if not df.empty:
        print_summary(df)