"""
eval_consistency.py — Compute consistency metrics between model predictions and
ground-truth labels.

Takes two CSV files:
  1. Ground truth (CAIDA format):  comm,cat
     e.g. 174:10,action

  2. Predictions (model output):   community,predicted_label,predicted_class,prob_*,...
     e.g. 0:11179,0,action,0.88466,0.11534

Computes on the intersection of communities:
  - Overall accuracy / macro F1 / weighted F1
  - Per-class precision / recall / F1 / support
  - Per-AS metrics (communities grouped by AS prefix, e.g. "174:2121" → AS 174)

Usage:
  python evaluation/eval_consistency.py \
      --ground_truth /path/to/caida_labels.csv \
      --predictions /path/to/predictions.csv \
      --output_dir ./consistency_results \
      --min_as_samples 5
"""

import sys, os
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import json
import argparse
import warnings
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


def load_ground_truth(path: str) -> pd.DataFrame:
    """Load CAIDA-format ground truth: comm,cat

    Returns DataFrame with columns: community, true_label_str
    """
    df = pd.read_csv(path)
    # Normalise column names (handle comm / community variance)
    col_map = {}
    for c in df.columns:
        c_stripped = c.strip()
        if c_stripped.lower() in ("comm", "community"):
            col_map[c] = "community"
        elif c_stripped.lower() in ("cat", "category", "label", "class", "true_label"):
            col_map[c] = "true_label_str"
    df = df.rename(columns=col_map)

    if "community" not in df.columns:
        raise KeyError(f"Ground truth file must have a 'comm' or 'community' column. Found: {list(df.columns)}")
    if "true_label_str" not in df.columns:
        raise KeyError(f"Ground truth file must have a 'cat' or 'category' column. Found: {list(df.columns)}")

    df["community"] = df["community"].astype(str).str.strip()
    df["true_label_str"] = df["true_label_str"].astype(str).str.strip()
    return df[["community", "true_label_str"]]


def load_predictions(path: str) -> pd.DataFrame:
    """Load model-output predictions CSV.

    Expected columns: community, predicted_label, predicted_class, prob_*

    Returns DataFrame with columns: community, pred_label (int), pred_class_str
    """
    df = pd.read_csv(path)
    col_map = {}
    for c in df.columns:
        c_stripped = c.strip()
        if c_stripped.lower() in ("comm", "community"):
            col_map[c] = "community"
        elif c_stripped.lower() in ("predicted_label", "pred_label"):
            col_map[c] = "pred_label"
        elif c_stripped.lower() in ("predicted_class", "pred_class"):
            col_map[c] = "pred_class_str"
    df = df.rename(columns=col_map)

    if "community" not in df.columns:
        raise KeyError(f"Prediction file must have a 'community' column. Found: {list(df.columns)}")
    if "pred_label" not in df.columns:
        raise KeyError(f"Prediction file must have a 'predicted_label' column. Found: {list(df.columns)}")
    if "pred_class_str" not in df.columns:
        raise KeyError(f"Prediction file must have a 'predicted_class' column. Found: {list(df.columns)}")

    df["community"] = df["community"].astype(str).str.strip()
    df["pred_label"] = df["pred_label"].astype(int)
    df["pred_class_str"] = df["pred_class_str"].astype(str).str.strip()
    return df[["community", "pred_label", "pred_class_str"]]


def extract_asn(community: str) -> str:
    """Extract AS number prefix from a community string like '174:2121' → '174'."""
    return community.split(":")[0]


def build_label_mapping(gt_df: pd.DataFrame, pred_df: pd.DataFrame) -> dict:
    """Build a consistent string→int label mapping from both sources.

    Priority: use pred_df's mapping (pred_label ↔ pred_class_str), then extend
    with any ground-truth categories not present in predictions.
    """
    # Build mapping from predictions
    label_map = {}
    for _, row in pred_df[["pred_label", "pred_class_str"]].drop_duplicates().iterrows():
        label_map[row["pred_class_str"]] = int(row["pred_label"])

    # Add any ground-truth categories missing from predictions
    extra_labels = set(gt_df["true_label_str"].unique()) - set(label_map.keys())
    next_idx = max(label_map.values()) + 1 if label_map else 0
    for cat in sorted(extra_labels):
        label_map[cat] = next_idx
        next_idx += 1

    return label_map


def compute_overall_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: list) -> dict:
    """Compute overall accuracy, macro/weighted F1, and per-class metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # Per-class metrics
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0
    )

    return {
        "accuracy": round(float(acc), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "macro_precision": round(float(macro_precision), 6),
        "macro_recall": round(float(macro_recall), 6),
        "per_class": {k: {mk: round(float(mv), 6) if isinstance(mv, (int, float, np.floating)) else mv
                          for mk, mv in v.items()}
                      for k, v in report.items() if k not in ("accuracy", "macro avg", "weighted avg")},
    }


def compute_per_as_metrics(communities: np.ndarray, y_true: np.ndarray,
                           y_pred: np.ndarray, class_names: list,
                           min_samples: int = 5) -> dict:
    """Group communities by AS prefix and compute per-AS accuracy / macro F1.

    Only AS values with >= min_samples communities in the intersection are included
    in aggregate statistics. All AS values are included in the per_as detail table.
    """
    as_groups = defaultdict(list)
    for i, comm in enumerate(communities):
        asn = extract_asn(comm)
        as_groups[asn].append(i)

    per_as = {}
    acc_list = []
    f1_list = []
    n_list = []

    for asn, indices in sorted(as_groups.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0):
        n = len(indices)
        idx_arr = np.array(indices)
        yt_as = y_true[idx_arr]
        yp_as = y_pred[idx_arr]

        as_acc = float(accuracy_score(yt_as, yp_as))
        as_f1 = float(f1_score(yt_as, yp_as, average="macro", zero_division=0))

        entry = {"asn": asn, "n_communities": n, "accuracy": round(as_acc, 6),
                 "macro_f1": round(as_f1, 6)}

        # Per-class breakdown for this AS (only if >1 class present)
        unique_true = set(yt_as)
        if len(unique_true) > 1:
            per_class_as = {}
            for cls_idx in sorted(unique_true):
                cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f"class_{cls_idx}"
                mask_t = (yt_as == cls_idx)
                mask_p = (yp_as == cls_idx)
                cls_prec = float(precision_score(yt_as, yp_as, labels=[cls_idx],
                                                  average=None, zero_division=0)[0])
                cls_rec = float(recall_score(yt_as, yp_as, labels=[cls_idx],
                                              average=None, zero_division=0)[0])
                per_class_as[cls_name] = {"precision": round(cls_prec, 6),
                                          "recall": round(cls_rec, 6),
                                          "support": int(mask_t.sum())}
            entry["per_class"] = per_class_as

        per_as[asn] = entry

        if n >= min_samples:
            acc_list.append(as_acc)
            f1_list.append(as_f1)
            n_list.append(n)

    # Aggregate statistics (only for AS with >= min_samples)
    if acc_list:
        agg = {
            "num_as_above_threshold": len(acc_list),
            "min_samples_threshold": min_samples,
            "mean_accuracy": round(float(np.mean(acc_list)), 6),
            "std_accuracy": round(float(np.std(acc_list)), 6),
            "mean_macro_f1": round(float(np.mean(f1_list)), 6),
            "std_macro_f1": round(float(np.std(f1_list)), 6),
            "mean_n_communities": round(float(np.mean(n_list)), 2),
            "median_n_communities": round(float(np.median(n_list)), 2),
        }
    else:
        agg = {"num_as_above_threshold": 0, "min_samples_threshold": min_samples,
               "error": "No AS met the minimum sample threshold"}

    return {"aggregate": agg, "per_as": per_as}


def print_report(overall: dict, per_as: dict, label_map: dict, min_samples: int):
    """Print a human-readable summary report."""
    # Build reverse label map
    id_to_name = {v: k for k, v in label_map.items()}
    class_names = [id_to_name[i] for i in sorted(id_to_name.keys())]

    print("\n" + "=" * 65)
    print("  CONSISTENCY EVALUATION REPORT")
    print("=" * 65)

    # Overall
    print(f"\n  Overall Metrics ({overall.get('n_samples', '?')} communities):")
    print(f"    Accuracy:      {overall['accuracy']:.4f}")
    print(f"    Macro F1:      {overall['macro_f1']:.4f}")
    print(f"    Weighted F1:   {overall['weighted_f1']:.4f}")
    print(f"    Macro Prec:    {overall['macro_precision']:.4f}")
    print(f"    Macro Recall:  {overall['macro_recall']:.4f}")

    # Per-class
    print(f"\n  Per-Class Metrics:")
    header = f"  {'Class':<18s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for cls_name in class_names:
        if cls_name in overall["per_class"]:
            m = overall["per_class"][cls_name]
            print(f"  {cls_name:<18s} {m['precision']:10.4f} {m['recall']:10.4f} "
                  f"{m['f1-score']:10.4f} {m['support']:8.0f}")

    # Per-AS
    agg = per_as["aggregate"]
    print(f"\n  Per-AS Metrics (AS prefix before colon, min {min_samples} communities):")
    if "error" in agg:
        print(f"    {agg['error']}")
        return

    print(f"    AS values above threshold: {agg['num_as_above_threshold']}")
    print(f"    Mean accuracy:   {agg['mean_accuracy']:.4f}  (±{agg['std_accuracy']:.4f})")
    print(f"    Mean macro F1:   {agg['mean_macro_f1']:.4f}  (±{agg['std_macro_f1']:.4f})")
    print(f"    Communities/AS:  mean={agg['mean_n_communities']:.1f}, median={agg['median_n_communities']:.1f}")

    # Top / bottom AS by F1
    as_entries = [(asn, v) for asn, v in per_as["per_as"].items()
                   if v["n_communities"] >= min_samples]
    as_entries.sort(key=lambda x: x[1]["macro_f1"], reverse=True)

    top_n = min(10, len(as_entries))
    print(f"\n  Top {top_n} AS by Macro F1:")
    print(f"  {'AS':>8s}  {'Communities':>12s}  {'Accuracy':>10s}  {'Macro F1':>10s}")
    print("  " + "-" * 48)
    for asn, entry in as_entries[:top_n]:
        print(f"  {asn:>8s}  {entry['n_communities']:12d}  {entry['accuracy']:10.4f}  {entry['macro_f1']:10.4f}")

    if len(as_entries) > top_n:
        print(f"\n  Bottom {min(top_n, len(as_entries)-top_n)} AS by Macro F1:")
        print(f"  {'AS':>8s}  {'Communities':>12s}  {'Accuracy':>10s}  {'Macro F1':>10s}")
        print("  " + "-" * 48)
        for asn, entry in as_entries[-top_n:]:
            print(f"  {asn:>8s}  {entry['n_communities']:12d}  {entry['accuracy']:10.4f}  {entry['macro_f1']:10.4f}")

    print("\n" + "=" * 65)


def main():
    parser = argparse.ArgumentParser(
        description="Compute consistency metrics between model predictions and ground truth."
    )
    parser.add_argument("--ground_truth", type=str, required=True,
                        help="Path to CAIDA ground truth CSV (columns: comm,cat)")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to model predictions CSV (columns: community,predicted_label,predicted_class,prob_*)")
    parser.add_argument("--output_dir", type=str, default="./consistency_results",
                        help="Directory to save detailed results. Default: ./consistency_results")
    parser.add_argument("--min_as_samples", type=int, default=5,
                        help="Minimum communities per AS for aggregate statistics. Default: 5")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # ── Load ──
    print("=" * 60)
    print("[1/3] Loading data")
    print("=" * 60)
    gt_df = load_ground_truth(args.ground_truth)
    print(f"  Ground truth: {len(gt_df)} communities, "
          f"{gt_df['true_label_str'].nunique()} categories")

    pred_df = load_predictions(args.predictions)
    print(f"  Predictions:  {len(pred_df)} communities, "
          f"{pred_df['pred_class_str'].nunique()} predicted classes")

    # ── Intersect ──
    print("\n" + "=" * 60)
    print("[2/3] Computing metrics on intersection")
    print("=" * 60)

    # Build label mapping from predictions
    label_map = build_label_mapping(gt_df, pred_df)
    id_to_name = {v: k for k, v in label_map.items()}
    class_names = [id_to_name[i] for i in sorted(id_to_name.keys())]
    print(f"  Label mapping: {label_map}")
    print(f"  Classes: {class_names}")

    # Map ground-truth category strings to integers
    gt_df["true_label"] = gt_df["true_label_str"].map(label_map)

    # Drop ground-truth categories that could not be mapped
    gt_mapped = gt_df.dropna(subset=["true_label"])
    if len(gt_mapped) < len(gt_df):
        print(f"  WARNING: {len(gt_df) - len(gt_mapped)} ground-truth rows dropped "
              f"(category not in label map)")

    # Merge on community
    merged = gt_mapped.merge(pred_df, on="community", how="inner")
    print(f"  Intersection: {len(merged)} communities "
          f"({len(merged) / max(len(gt_mapped), 1) * 100:.1f}% of ground truth, "
          f"{len(merged) / max(len(pred_df), 1) * 100:.1f}% of predictions)")

    if len(merged) == 0:
        print("\n  ERROR: No overlapping communities found. Check input files.")
        sample_gt = set(gt_df["community"].head(5))
        sample_pred = set(pred_df["community"].head(5))
        print(f"  Sample GT communities:  {sample_gt}")
        print(f"  Sample pred communities: {sample_pred}")
        return

    y_true = merged["true_label"].astype(int).values
    y_pred = merged["pred_label"].astype(int).values
    communities = merged["community"].values

    # ── Compute metrics ──
    overall = compute_overall_metrics(y_true, y_pred, class_names)
    overall["n_samples"] = len(y_true)
    overall["n_gt_categories"] = gt_df["true_label_str"].nunique()
    overall["n_pred_categories"] = pred_df["pred_class_str"].nunique()

    per_as = compute_per_as_metrics(communities, y_true, y_pred, class_names,
                                    min_samples=args.min_as_samples)

    # ── Output ──
    print("\n" + "=" * 60)
    print("[3/3] Saving results")
    print("=" * 60)

    # Human-readable report
    print_report(overall, per_as, label_map, args.min_as_samples)

    # JSON: full metrics
    metrics_json = {
        "ground_truth_path": os.path.abspath(args.ground_truth),
        "predictions_path": os.path.abspath(args.predictions),
        "intersection_n": len(y_true),
        "label_map": label_map,
        "overall": overall,
        "per_as": per_as,
        "timestamp": timestamp,
    }
    json_path = os.path.join(output_dir, "consistency_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics_json, f, indent=2, ensure_ascii=False)
    print(f"  Full metrics: {json_path}")

    # CSV: per-AS detail table
    as_rows = []
    for asn, entry in per_as["per_as"].items():
        as_rows.append({
            "asn": asn,
            "n_communities": entry["n_communities"],
            "accuracy": entry["accuracy"],
            "macro_f1": entry["macro_f1"],
        })
    if as_rows:
        as_df = pd.DataFrame(as_rows)
        as_df = as_df.sort_values("n_communities", ascending=False)
        as_csv_path = os.path.join(output_dir, "per_as_metrics.csv")
        as_df.to_csv(as_csv_path, index=False)
        print(f"  Per-AS detail: {as_csv_path}")

    # CSV: per-AS per-class detail (pivoted)
    per_class_rows = []
    for asn, entry in per_as["per_as"].items():
        if "per_class" in entry:
            for cls_name, cls_metrics in entry["per_class"].items():
                per_class_rows.append({
                    "asn": asn,
                    "n_communities": entry["n_communities"],
                    "class": cls_name,
                    "precision": cls_metrics["precision"],
                    "recall": cls_metrics["recall"],
                    "support": cls_metrics["support"],
                })
    if per_class_rows:
        pc_df = pd.DataFrame(per_class_rows)
        pc_csv_path = os.path.join(output_dir, "per_as_per_class_metrics.csv")
        pc_df.to_csv(pc_csv_path, index=False)
        print(f"  Per-AS per-class: {pc_csv_path}")

    # Confusion matrix CSV
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_df = pd.DataFrame(cm, index=[f"true_{c}" for c in class_names],
                         columns=[f"pred_{c}" for c in class_names])
    cm_path = os.path.join(output_dir, "confusion_matrix.csv")
    cm_df.to_csv(cm_path)
    print(f"  Confusion matrix: {cm_path}")

    print(f"\n  All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
