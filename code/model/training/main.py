"""
main.py — Training, validation, and testing pipeline for HybridCommunityModel.
"""
import sys, os
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import json
import warnings
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from core.config import Config
from core.data_utils import (
    load_as_relationships,
    load_as_rank_features,
    load_community_paths,
    load_labels,
    split_dataset,
    FeatureBuilder,
    set_seed,
    sample_paths,
    CommunityDataset,
    collate_fn,
    forward_batch,
    evaluate,
    collect_predictions,
)
from core.model import HybridCommunityModel, build_loss_fn


def get_device(cfg) -> torch.device:
    if cfg.use_cuda and torch.cuda.is_available():
        torch.cuda.set_device(cfg.gpu_id)
        return torch.device(f"cuda:{cfg.gpu_id}")
    return torch.device("cpu")


def _compute_metrics(y_true, y_pred, class_names) -> dict:
    """Compute accuracy, macro/weighted F1, and per-class precision/recall/F1/support."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=1)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=1)
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for name in class_names:
        entry = report.get(name, {})
        per_class[name] = {
            "precision": round(float(entry.get("precision", 0.0)), 4),
            "recall": round(float(entry.get("recall", 0.0)), 4),
            "f1": round(float(entry.get("f1-score", 0.0)), 4),
            "support": int(entry.get("support", 0)),
        }
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class,
    }


def external_test_evaluation(model, cfg, labels, label_map, device, save_dir,
                             experiment_name, rel_dict, as_rank_dict):
    """Evaluate model on the external test set (test.csv) and save metrics/plots."""
    ext_raw = load_community_paths(cfg.test_comm_path, cfg.max_path_len)
    ext_filtered = [d for d in ext_raw if d["community"] in labels]
    if not ext_filtered:
        print("  [WARNING] No labeled samples in external test set.")
        return {"ext_accuracy": 0.0, "ext_macro_f1": 0.0,
                "ext_weighted_f1": 0.0, "ext_per_class": {}}

    quality_dim = 4 if cfg.use_enhanced_quality else 2
    fb = FeatureBuilder(
        rel_dict,
        as_rank_dict,
        cfg.max_path_len,
        as_feat_dim=cfg.as_feat_dim,
        use_enhanced_quality=cfg.use_enhanced_quality,
    )
    ext_ds = CommunityDataset(ext_filtered, labels, fb, cfg)
    ext_loader = DataLoader(ext_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
                            collate_fn=collate_fn)

    yt, yp = collect_predictions(model, ext_loader, device)
    class_names = [label_map[i] for i in sorted(label_map)]
    metrics = _compute_metrics(yt, yp, class_names)
    acc = metrics["accuracy"]
    f1 = metrics["macro_f1"]

    # Save classification report
    report = classification_report(yt, yp, target_names=class_names, digits=4)
    report_path = os.path.join(save_dir, f"{experiment_name}_ext_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    # Confusion matrix plot
    cm = confusion_matrix(yt, yp)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names, yticklabels=class_names,
           title=f"External Test Confusion Matrix\nAccuracy: {acc:.4f}",
           ylabel='True label',
           xlabel='Predicted label')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    cm_path = os.path.join(save_dir, f"{experiment_name}_ext_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()

    print(f"\nExternal Test ({len(ext_filtered)} samples) -> Acc: {acc:.4f}, Macro F1: {f1:.4f}")
    return {
        "ext_accuracy": metrics["accuracy"],
        "ext_macro_f1": metrics["macro_f1"],
        "ext_weighted_f1": metrics["weighted_f1"],
        "ext_per_class": metrics["per_class"],
    }


def run_single_experiment(cfg) -> dict:
    cfg.validate()
    set_seed(cfg.seed)

    os.makedirs("saved_models", exist_ok=True)
    os.makedirs(cfg.plot_save_path, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"saved_models/best_exp={cfg.experiment_name}_{timestamp}.pt"
    config_filename = model_filename.replace(".pt", "_config.json")
    labelmap_filename = model_filename.replace(".pt", "_label_map.json")

    device = get_device(cfg)
    print(f"[{cfg.experiment_name}] device={device}  batch_size={cfg.batch_size}")
    print(cfg)

    # --- Data loading ---
    rel_dict = load_as_relationships(cfg.rel_path)
    as_rank_dict = load_as_rank_features(cfg.as_rank_path)
    raw_data = load_community_paths(cfg.comm_path, cfg.max_path_len)
    labels, label_map = load_labels(cfg.label_path, cfg.label_col)

    train_d, val_d, test_d = split_dataset(raw_data, cfg.train_ratio, cfg.val_ratio, cfg.test_ratio,
                                           random_state=cfg.seed)

    quality_dim = 4 if cfg.use_enhanced_quality else 2
    fb = FeatureBuilder(rel_dict, as_rank_dict, cfg.max_path_len,
                        as_feat_dim=cfg.as_feat_dim,
                        use_enhanced_quality=cfg.use_enhanced_quality)

    num_classes = len(label_map)
    print(f"  num_classes={num_classes}  train={len(train_d)}  val={len(val_d)}  test={len(test_d)}")

    def make_loader(split_data, shuffle):
        ds = CommunityDataset(split_data, labels, fb, cfg)
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                          num_workers=cfg.num_workers, pin_memory=cfg.pin_memory and device.type == "cuda",
                          collate_fn=collate_fn)

    train_loader = make_loader(train_d, shuffle=True)
    val_loader = make_loader(val_d, shuffle=False)
    test_loader = make_loader(test_d, shuffle=False)

    # --- Model ---
    model = HybridCommunityModel(
        as_feat_dim=cfg.as_feat_dim,
        rel_vocab_size=cfg.rel_vocab_size,
        hidden_dim=cfg.hidden_dim,
        num_classes=num_classes,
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

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = build_loss_fn(cfg)
    scaler = GradScaler() if cfg.fp16 and device.type == "cuda" else None

    best_val_f1 = 0.0
    no_improve = 0

    for ep in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        valid_steps = 0
        yt_train, yp_train = [], []

        for batch in tqdm(train_loader, desc=f"Ep {ep+1:4d} train", leave=False):
            if batch is None:
                continue
            y = batch["label"].to(device)
            opt.zero_grad()

            if scaler is not None:
                with autocast():
                    logits, _ = forward_batch(model, batch, device, training=True)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
            else:
                logits, _ = forward_batch(model, batch, device, training=True)
                loss = loss_fn(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                opt.step()

            total_loss += loss.item()
            valid_steps += 1
            yt_train.extend(y.cpu().tolist())
            yp_train.extend(logits.argmax(dim=1).cpu().tolist())

        if valid_steps == 0:
            continue

        tr_loss = total_loss / valid_steps
        tr_f1 = f1_score(yt_train, yp_train, average="macro", zero_division=1)
        val_f1 = evaluate(model, val_loader, device)

        print(f"Ep {ep+1:4d} | loss {tr_loss:.4f} | tr_f1 {tr_f1:.4f} | val_f1 {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), model_filename)
            # Save config and label map alongside checkpoint for inference
            with open(config_filename, "w") as f:
                json.dump(cfg.to_dict(), f, indent=2)
            with open(labelmap_filename, "w") as f:
                json.dump(label_map, f, indent=2)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                print(f"  Early stopping at epoch {ep+1}")
                break

    # --- Internal test evaluation ---
    model.load_state_dict(torch.load(model_filename, map_location=device, weights_only=True))
    tt, tp = collect_predictions(model, test_loader, device)

    class_names = [label_map[i] for i in sorted(label_map)]
    print("\n" + "=" * 50)
    print("Internal Test Set Results:")
    print(classification_report(tt, tp, target_names=class_names, digits=4))
    test_metrics = _compute_metrics(tt, tp, class_names)

    # --- External test evaluation ---
    ext_metrics = external_test_evaluation(
        model, cfg, labels, label_map, device, cfg.plot_save_path,
        cfg.experiment_name, rel_dict, as_rank_dict,
    )

    result = {
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "weighted_f1": test_metrics["weighted_f1"],
        "per_class": test_metrics["per_class"],
        "best_val_f1": round(float(best_val_f1), 4),
        "ext_accuracy": ext_metrics["ext_accuracy"],
        "ext_macro_f1": ext_metrics["ext_macro_f1"],
        "ext_weighted_f1": ext_metrics["ext_weighted_f1"],
        "ext_per_class": ext_metrics["ext_per_class"],
        "seed": cfg.seed,
        "experiment_name": cfg.experiment_name,
    }
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split + init.")
    args = parser.parse_args()

    cfg = Config()
    cfg.seed = args.seed
    cfg.use_global_diff = True
    cfg.use_pairwise_branch = True
    cfg.use_gating = True
    metrics = run_single_experiment(cfg)
    print(f"\nFinal metrics: {metrics}")
