"""
predict.py — Load a trained model and classify new (unlabeled) BGP community data.

Auto-detects the model config and label map from files saved alongside the
checkpoint during training. The input CSV needs community, on_path_set, and
off_path_set columns (same format as train.csv), but does NOT require labels.

Uses streaming: reads CSV in chunks, processes incrementally, and writes
results to disk as it goes — avoids loading all data into memory.

Usage:
  python predict.py --model_path saved_models/best_exp=Full_Model_20260506_120000.pt \
                    --data_path /path/to/new_data.csv \
                    --output_dir ./predictions

  python predict.py --model_path <checkpoint.pt> --data_path <data.csv> \
                    --config_path <config.json> --label_map_path <label_map.json>
"""

import os
import sys
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import csv
import json
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore")

from core.config import Config
from core.data_utils import (
    load_as_relationships,
    load_as_rank_features,
    parse_path_string,
    FeatureBuilder,
    CommunityDataset,
    collate_fn,
    forward_batch,
)
from core.model import HybridCommunityModel


def auto_detect_meta(model_path: str):
    """Find config.json and label_map.json alongside the checkpoint."""
    config_path = model_path.replace(".pt", "_config.json")
    labelmap_path = model_path.replace(".pt", "_label_map.json")

    if not os.path.exists(config_path):
        config_path = None
    if not os.path.exists(labelmap_path):
        labelmap_path = None

    return config_path, labelmap_path


def load_model_and_meta(model_path: str, config_path: str = None,
                        label_map_path: str = None, device=None):
    """Load model checkpoint, config, and label map.

    If config_path or label_map_path are not provided, auto-detect from
    files saved alongside the checkpoint (*_config.json, *_label_map.json).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # Auto-detect config and label map
    auto_cfg, auto_lm = auto_detect_meta(model_path)
    if config_path is None:
        config_path = auto_cfg
    if label_map_path is None:
        label_map_path = auto_lm

    # Load config
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        cfg = Config.from_dict(config_dict)
        print(f"  Config loaded: {config_path}")
    else:
        print("  WARNING: No config found. Using default Config — may not match checkpoint.")
        cfg = Config()

    # Load label map
    if label_map_path and os.path.exists(label_map_path):
        with open(label_map_path, "r") as f:
            label_map = json.load(f)
        # JSON keys are strings; convert to int
        label_map = {int(k): v for k, v in label_map.items()}
        print(f"  Label map loaded: {label_map_path}")
    else:
        print("  WARNING: No label map found. Using generic class indices.")
        label_map = {i: f"class_{i}" for i in range(cfg.num_classes)}

    print(f"  num_classes={cfg.num_classes}, hidden_dim={cfg.hidden_dim}")

    # Build model
    quality_dim = 4 if cfg.use_enhanced_quality else 2
    model = HybridCommunityModel(
        as_feat_dim=cfg.as_feat_dim,
        rel_vocab_size=cfg.rel_vocab_size,
        hidden_dim=cfg.hidden_dim,
        num_classes=cfg.num_classes,
        transformer_layers=cfg.transformer_layers,
        num_heads=cfg.num_heads,
        use_rel_bias=cfg.use_rel_bias,
        use_per_head_bias=cfg.use_per_head_rel_bias,
        use_global_bias=cfg.use_global_rel_bias,
        use_seq_attn=cfg.use_seq_attn,
        use_path_attn=cfg.use_path_attn,
        use_global_diff=cfg.use_global_diff,
        use_pairwise_branch=cfg.use_pairwise_branch,
        pairwise_top_k=cfg.pairwise_top_k,
        max_origins_per_sample=cfg.max_origins_per_community,
        use_gating=cfg.use_gating,
        gate_hidden_dim=cfg.gate_hidden_dim,
        gate_fixed_alpha=cfg.gate_fixed_alpha,
        ablate_as_struct=cfg.ablate_as_struct,
        ablate_relation=cfg.ablate_relation,
        ablate_path_quality=cfg.ablate_path_quality,
        ablate_as_rank=cfg.ablate_as_rank,
        attention_temperature=1.0,
        quality_dim=quality_dim,
        dropout=cfg.dropout_rate,
        path_dropout=cfg.path_dropout_rate,
    ).to(device)

    state = torch.load(model_path, map_location=device, weights_only=True)
    try:
        model.load_state_dict(state, strict=True)
        print("  Model loaded (strict=True)")
    except RuntimeError:
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"  Model loaded (strict=False). Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    model.eval()

    return model, cfg, label_map, device


def count_csv_lines(file_path: str) -> int:
    """Count data lines in CSV (excluding header). Fast — only reads newlines."""
    with open(file_path, "r", encoding="utf-8") as f:
        next(f)  # skip header
        return sum(1 for _ in f)


def _parse_chunk(df_chunk: pd.DataFrame, max_len: int) -> list:
    """Convert a pandas DataFrame chunk into the list-of-dicts format."""
    data = []
    for _, row in df_chunk.iterrows():
        comm_str = str(row["community"])
        try:
            community_as = int(comm_str.split(":")[0])
        except (ValueError, IndexError):
            community_as = 0
        data.append({
            "community": comm_str,
            "on_paths": parse_path_string(row.get("on_path_set", ""), max_len),
            "off_paths": parse_path_string(row.get("off_path_set", ""), max_len),
            "community_as": community_as,
        })
    return data


def _build_chunk_loader(chunk_data: list, fb: FeatureBuilder, cfg: Config, device: torch.device):
    """Build a DataLoader for a single chunk of parsed community data."""
    dummy_labels = {d["community"]: 0 for d in chunk_data}
    ds = CommunityDataset(chunk_data, dummy_labels, fb, cfg)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                      num_workers=0, pin_memory=(device.type == "cuda"),
                      collate_fn=collate_fn)


def streaming_predict(model, cfg, label_map, device, data_path,
                      fb, output_path,
                      chunk_size=640):
    """Stream CSV in chunks, predict, and write results incrementally.

    The pipeline:
    1. Count total lines for progress tracking
    2. Read CSV in chunks (chunk_size rows at a time)
    3. For each chunk: parse paths → build DataLoader → GPU inference → write rows
    4. None of the intermediate results accumulate beyond one chunk.

    Returns (total_processed, class_counts) for summary generation.
    """
    # Step 1: count lines
    print("  Counting total communities...")
    total_lines = count_csv_lines(data_path)
    print(f"  Total: {total_lines:,} communities")
    if total_lines == 0:
        raise ValueError(f"No data rows found in {data_path}")

    # Step 2: prepare CSV output
    class_names = [label_map.get(i, f"class_{i}") for i in range(cfg.num_classes)]
    fieldnames = ["community", "predicted_label", "predicted_class"] + \
                 [f"prob_{name}" for name in class_names]

    class_counts = {}
    total_processed = 0

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        pbar = tqdm(total=total_lines, desc="  Predicting", unit="comm",
                    ncols=100, mininterval=1.0)

        for df_chunk in pd.read_csv(data_path, chunksize=chunk_size):
            chunk_data = _parse_chunk(df_chunk, cfg.max_path_len)
            if not chunk_data:
                continue

            comm_list = [d["community"] for d in chunk_data]
            loader = _build_chunk_loader(chunk_data, fb, cfg, device)

            chunk_preds = []
            chunk_probs_parts = []

            with torch.no_grad():
                for batch in loader:
                    if batch is None:
                        continue
                    logits, _ = forward_batch(model, batch, device, training=False)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    preds = np.argmax(probs, axis=1)
                    chunk_preds.extend(preds.tolist())
                    chunk_probs_parts.append(probs)

            if chunk_probs_parts:
                chunk_probs = np.concatenate(chunk_probs_parts, axis=0)
            else:
                chunk_probs = np.zeros((0, cfg.num_classes))

            # Write rows immediately — no accumulation across chunks
            for i, comm in enumerate(comm_list):
                pred_class = int(chunk_preds[i])
                row = {
                    "community": comm,
                    "predicted_label": pred_class,
                    "predicted_class": label_map.get(pred_class, f"class_{pred_class}"),
                }
                for c in range(chunk_probs.shape[1]):
                    row[f"prob_{label_map.get(c, f'class_{c}')}"] = round(float(chunk_probs[i, c]), 6)
                writer.writerow(row)
                class_counts[pred_class] = class_counts.get(pred_class, 0) + 1

            total_processed += len(comm_list)
            pbar.update(len(comm_list))

        pbar.close()

    return total_processed, class_counts


def main():
    parser = argparse.ArgumentParser(
        description="Classify new unlabeled BGP community data using a trained model."
    )
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to new CSV file (columns: community, on_path_set, off_path_set)")
    parser.add_argument("--output_dir", type=str, default="./predictions",
                        help="Directory to save prediction results")
    parser.add_argument("--config_path", type=str, default=None,
                        help="Path to config JSON (auto-detected if saved alongside .pt)")
    parser.add_argument("--label_map_path", type=str, default=None,
                        help="Path to label_map JSON (auto-detected if saved alongside .pt)")
    parser.add_argument("--chunk_size", type=int, default=640,
                        help="Rows per CSV chunk (controls memory usage). Default: 640")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # ── Step 1/4: Load model and metadata ──
    print("=" * 60)
    print("[1/4] Loading model and metadata")
    print("=" * 60)
    model, cfg, label_map, device = load_model_and_meta(
        args.model_path, args.config_path, args.label_map_path
    )

    # ── Step 2/4: Load reference data ──
    print("\n" + "=" * 60)
    print("[2/4] Loading reference data (AS relationships & features)")
    print("=" * 60)
    rel_dict = load_as_relationships(cfg.rel_path)
    print(f"  AS relationships: {len(rel_dict)} entries")
    as_rank_dict = load_as_rank_features(cfg.as_rank_path)
    print(f"  AS rank features: {len(as_rank_dict)} ASNs")

    fb = FeatureBuilder(
        rel_dict, as_rank_dict, cfg.max_path_len,
        as_feat_dim=cfg.as_feat_dim,
        use_enhanced_quality=cfg.use_enhanced_quality,
    )

    # ── Step 3/4: Streaming inference ──
    print("\n" + "=" * 60)
    print(f"[3/4] Running streaming inference (chunk_size={args.chunk_size})")
    print("=" * 60)
    pred_path = os.path.join(output_dir, "predictions.csv")

    total_processed, class_counts = streaming_predict(
        model=model, cfg=cfg, label_map=label_map, device=device,
        data_path=args.data_path,
        fb=fb,
        output_path=pred_path, chunk_size=args.chunk_size,
    )

    # ── Step 4/4: Save summary ──
    print("\n" + "=" * 60)
    print("[4/4] Saving summary")
    print("=" * 60)

    summary = {
        "model_path": os.path.abspath(args.model_path),
        "data_path": os.path.abspath(args.data_path),
        "num_communities": total_processed,
        "num_classes": cfg.num_classes,
        "label_map": label_map,
        "class_distribution": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "timestamp": timestamp,
    }
    summary_path = os.path.join(output_dir, "prediction_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Predictions: {pred_path}")
    print(f"  Summary:     {summary_path}")

    # Class distribution table
    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)
    print(f"Total communities classified: {total_processed:,}")
    print(f"Classes: {cfg.num_classes}")
    print(f"Class distribution:")
    for label in sorted(class_counts.keys()):
        count = class_counts[label]
        cls_name = label_map.get(int(label), f"class_{label}")
        pct = 100.0 * count / total_processed if total_processed > 0 else 0.0
        print(f"  {cls_name:20s} (label={label}): {count:8d} ({pct:5.1f}%)")

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
