"""
auto_tuner_multi.py — Parallel hyperparameter optimization for HybridCommunityModel.
Supports multi-GPU and single-GPU multi-worker via shared Optuna SQLite study.
Usage:
    4 GPUs, 2 workers per GPU (8 total):
        python auto_tuner_multi.py --gpus 0,1,2,3 --n-jobs 8 --n-trials 200 --epochs 400
    Single GPU, 4 workers:
        python auto_tuner_multi.py --gpus 0 --n-jobs 4 --n-trials 150 --epochs 300
    Single worker (same as auto_tuner.py):
        python auto_tuner_multi.py --gpus 0 --n-jobs 1 --n-trials 200 --epochs 500
"""

import os
import sys
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import time
import json
import argparse
import traceback
import gc
import warnings
import multiprocessing as mp

import numpy as np
import torch
from torch.utils.data import DataLoader
import optuna
from optuna.trial import TrialState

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
    CommunityDataset,
    collate_fn,
    evaluate,
    forward_batch,
)
from core.model import HybridCommunityModel, build_loss_fn


def config_to_dict(cfg: Config) -> dict:
    """Extract only non-property, non-callable attributes from Config."""
    d = {}
    for k in dir(cfg):
        if k.startswith('_'):
            continue
        v = getattr(cfg, k)
        if callable(v):
            continue
        if isinstance(getattr(Config, k, None), property):
            continue
        d[k] = v
    return d


def dict_to_config(d: dict) -> Config:
    """Create a Config instance from a dict of attributes."""
    cfg = Config()
    for k, v in d.items():
        if hasattr(cfg, k) and not isinstance(getattr(Config, k, None), property):
            try:
                setattr(cfg, k, v)
            except AttributeError:
                pass
    return cfg


def worker_process(worker_id: int, gpu_id: int,
                   total_trials: int,
                   storage_url: str, study_name: str,
                   search_epochs: int,
                   base_cfg_dict: dict,
                   extended_search: bool = False):
    """Each worker binds to a GPU, loads data, and runs Optuna trials from the shared study."""
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        print(f"[Worker {worker_id}] Using GPU {gpu_id}")
    else:
        print(f"[Worker {worker_id}] Using CPU")

    device = torch.device("cuda:0" if torch.cuda.is_available() and gpu_id is not None else "cpu")
    set_seed(42 + worker_id)

    # Reconstruct base Config
    cfg = dict_to_config(base_cfg_dict)

    # Load data independently
    rel_dict = load_as_relationships(cfg.rel_path)
    as_rank_dict = load_as_rank_features(cfg.as_rank_path)
    raw_data = load_community_paths(cfg.comm_path, cfg.max_path_len)
    labels, label_map = load_labels(cfg.label_path, cfg.label_col)
    train_data, val_data, _ = split_dataset(raw_data,
                                            cfg.train_ratio,
                                            cfg.val_ratio,
                                            cfg.test_ratio)

    quality_dim = 4 if cfg.use_enhanced_quality else 2

    def objective(trial):
        # Determine search space
        if extended_search:
            hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256, 512])
            valid_heads = [h for h in [2, 4, 8, 16] if hidden_dim % h == 0]
            num_heads = trial.suggest_categorical("num_heads", valid_heads)
            transformer_layers = trial.suggest_categorical("transformer_layers", [1, 2, 3, 4])
            dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.6)
            path_dropout_rate = trial.suggest_float("path_dropout_rate", 0.0, 0.6)
            lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
            gate_hidden_dim = trial.suggest_categorical("gate_hidden_dim", [8, 16, 32, 64])
            pairwise_top_k = trial.suggest_categorical("pairwise_top_k", [4, 8, 16, 32])
        else:
            hidden_dim = trial.suggest_categorical("hidden_dim", [64, 128, 256])
            valid_heads = [h for h in [2, 4, 8] if hidden_dim % h == 0]
            num_heads = trial.suggest_categorical("num_heads", valid_heads)
            transformer_layers = trial.suggest_categorical("transformer_layers", [1, 2, 3])
            dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
            path_dropout_rate = trial.suggest_float("path_dropout_rate", 0.0, 0.5)
            lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
            batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
            gate_hidden_dim = trial.suggest_categorical("gate_hidden_dim", [8, 16, 32])
            pairwise_top_k = trial.suggest_categorical("pairwise_top_k", [4, 8, 16])

        # Start from base config
        trial_cfg = dict_to_config(base_cfg_dict)
        trial_cfg.hidden_dim = hidden_dim
        trial_cfg.num_heads = num_heads
        trial_cfg.transformer_layers = transformer_layers
        trial_cfg.dropout_rate = dropout_rate
        trial_cfg.path_dropout_rate = path_dropout_rate
        trial_cfg.lr = lr
        trial_cfg.batch_size = batch_size
        trial_cfg.gate_hidden_dim = gate_hidden_dim
        trial_cfg.pairwise_top_k = pairwise_top_k
        trial_cfg.epochs = search_epochs
        trial_cfg.patience = max(10, search_epochs // 5)
        trial_cfg.use_global_diff = True
        trial_cfg.use_pairwise_branch = True
        trial_cfg.use_gating = True
        trial_cfg.use_focal_loss = True
        trial_cfg.validate()

        fb = FeatureBuilder(rel_dict, as_rank_dict, trial_cfg.max_path_len,
                            as_feat_dim=trial_cfg.as_feat_dim,
                            use_enhanced_quality=trial_cfg.use_enhanced_quality)
        train_ds = CommunityDataset(train_data, labels, fb, trial_cfg)
        val_ds = CommunityDataset(val_data, labels, fb, trial_cfg)

        train_loader = DataLoader(train_ds, batch_size=trial_cfg.batch_size, shuffle=True,
                                  collate_fn=collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))
        val_loader = DataLoader(val_ds, batch_size=trial_cfg.batch_size, shuffle=False,
                                collate_fn=collate_fn, num_workers=0, pin_memory=(device.type == "cuda"))

        model = HybridCommunityModel(
            as_feat_dim=trial_cfg.as_feat_dim,
            rel_vocab_size=trial_cfg.rel_vocab_size,
            hidden_dim=trial_cfg.hidden_dim,
            num_classes=len(label_map),
            transformer_layers=trial_cfg.transformer_layers,
            num_heads=trial_cfg.num_heads,
            use_rel_bias=trial_cfg.use_rel_bias,
            use_per_head_bias=trial_cfg.use_per_head_rel_bias,
            use_global_bias=trial_cfg.use_global_rel_bias,
            use_seq_attn=trial_cfg.use_seq_attn,
            use_path_attn=trial_cfg.use_path_attn,
            use_global_diff=trial_cfg.use_global_diff,
            use_pairwise_branch=trial_cfg.use_pairwise_branch,
            pairwise_top_k=trial_cfg.pairwise_top_k,
            max_origins_per_sample=trial_cfg.max_origins_per_community,
            use_gating=trial_cfg.use_gating,
            gate_hidden_dim=trial_cfg.gate_hidden_dim,
            gate_fixed_alpha=trial_cfg.gate_fixed_alpha,
            ablate_as_struct=trial_cfg.ablate_as_struct,
            ablate_relation=trial_cfg.ablate_relation,
            ablate_path_quality=trial_cfg.ablate_path_quality,
            ablate_as_rank=trial_cfg.ablate_as_rank,
            quality_dim=quality_dim,
            dropout=trial_cfg.dropout_rate,
            path_dropout=trial_cfg.path_dropout_rate,
            attention_temperature=1.0,
        ).to(device)

        loss_fn = build_loss_fn(trial_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=trial_cfg.lr,
                                      weight_decay=trial_cfg.weight_decay)

        best_val_f1 = 0.0
        no_improve = 0

        for ep in range(trial_cfg.epochs):
            model.train()
            for batch in train_loader:
                y = batch["label"].to(device)
                optimizer.zero_grad()
                logits, _ = forward_batch(model, batch, device, training=True)
                loss = loss_fn(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), trial_cfg.grad_clip_norm)
                optimizer.step()

            val_f1 = evaluate(model, val_loader, device)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= trial_cfg.patience:
                    break

            trial.report(val_f1, ep)
            if trial.should_prune():
                del model, optimizer, train_loader, val_loader
                torch.cuda.empty_cache()
                gc.collect()
                raise optuna.TrialPruned()

        print(f"[Worker {worker_id}] Trial {trial.number} completed, "
              f"Val Macro F1: {best_val_f1:.4f}")

        del model, optimizer, train_loader, val_loader
        torch.cuda.empty_cache()
        gc.collect()
        return best_val_f1

    # Connect to shared study and run trials
    try:
        study = optuna.load_study(study_name=study_name, storage=storage_url)
        while True:
            if len(study.trials) >= total_trials:
                print(f"[Worker {worker_id}] All {total_trials} trials completed, exiting.")
                break
            try:
                study.optimize(objective, n_trials=1, catch=(Exception,))
            except Exception as e:
                print(f"[Worker {worker_id}] Trial failed: {e}")
                traceback.print_exc()
    except KeyboardInterrupt:
        print(f"[Worker {worker_id}] Interrupted.")
    except Exception as e:
        print(f"[Worker {worker_id}] Fatal error: {e}")
        traceback.print_exc()


def run_parallel_optimization(n_trials: int = 200,
                              search_epochs: int = 400,
                              top_n: int = 5,
                              gpu_ids: list = None,
                              n_jobs: int = 1,
                              timeout: int = None,
                              extended_search: bool = False):
    """Launches worker processes to perform parallel hyperparameter search."""
    gpu_ids = gpu_ids or []
    if n_jobs is None:
        n_jobs = max(1, len(gpu_ids)) if gpu_ids else 1

    # Determine GPU allocation per worker
    if len(gpu_ids) == 1 and n_jobs > 1:
        print(f"Single GPU mode: all {n_jobs} workers will share GPU {gpu_ids[0]}.")
        gpu_allocation = [gpu_ids[0]] * n_jobs
    else:
        gpu_allocation = []
        for i in range(n_jobs):
            gpu = gpu_ids[i % len(gpu_ids)] if gpu_ids else None
            gpu_allocation.append(gpu)
        gpu_counts = {}
        for g in gpu_allocation:
            gpu_counts[g] = gpu_counts.get(g, 0) + 1
        print(f"Multi-GPU mode: {len(gpu_ids)} GPUs, {n_jobs} workers")
        for g, cnt in sorted(gpu_counts.items(), key=lambda x: (x[0] is None, x[0])):
            label = f"GPU {g}" if g is not None else "CPU"
            print(f"  {label}: {cnt} workers")

    print(f"Total trials: {n_trials}")
    print(f"Parallel workers: {n_jobs}")

    # Base config (extract only plain attributes)
    base_cfg = Config()
    base_cfg.use_global_diff = True
    base_cfg.use_pairwise_branch = True
    base_cfg.use_gating = True
    base_cfg.use_focal_loss = True
    base_cfg_dict = config_to_dict(base_cfg)

    storage_url = "sqlite:///optuna_study.db"
    study_name = "hybrid_community_tuning"

    # Create study
    try:
        optuna.delete_study(study_name=study_name, storage=storage_url)
    except:
        pass
    study = optuna.create_study(study_name=study_name,
                                storage=storage_url,
                                direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))

    processes = []
    for i in range(n_jobs):
        gpu = gpu_allocation[i]
        p = mp.Process(target=worker_process,
                       args=(i, gpu, n_trials, storage_url, study_name,
                             search_epochs, base_cfg_dict, extended_search))
        p.start()
        processes.append(p)

    # Monitor progress
    start_time = time.time()
    try:
        while any(p.is_alive() for p in processes):
            # Check timeout
            if timeout is not None and (time.time() - start_time) > timeout:
                print(f"\nTimeout ({timeout}s) reached. Terminating workers...")
                for p in processes:
                    p.terminate()
                break
            try:
                study_live = optuna.load_study(study_name=study_name, storage=storage_url)
                n_done = len(study_live.trials)
                best_val = study_live.best_value if n_done > 0 else None
                print(f"\r[Progress] Trials completed: {n_done}/{n_trials}", end="")
                if best_val is not None:
                    print(f"  Best Val F1: {best_val:.4f}", end="")
                sys.stdout.flush()
            except:
                pass
            time.sleep(5)
        print("\nAll workers finished.")
    except KeyboardInterrupt:
        print("\nInterrupted. Terminating workers...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.join()
        sys.exit(1)

    for p in processes:
        p.join()

    # Final analysis
    print("\n" + "=" * 60)
    print("OPTIMIZATION FINISHED")
    study_final = optuna.load_study(study_name=study_name, storage=storage_url)
    completed_trials = [t for t in study_final.trials if t.state == TrialState.COMPLETE]
    print(f"Completed trials: {len(completed_trials)} / {n_trials}")

    if len(completed_trials) == 0:
        print("No successful trials, exiting.")
        return

    print(f"Best trial value (Val Macro F1): {study_final.best_value:.4f}")
    print("Best params:")
    for k, v in study_final.best_params.items():
        print(f"  {k}: {v}")

    completed_trials.sort(key=lambda t: t.value, reverse=True)
    top_trials = completed_trials[:min(top_n, len(completed_trials))]

    top_results = []
    print(f"\nTop-{top_n} trials:")
    for rank, t in enumerate(top_trials, 1):
        print(f"  #{rank}: Trial {t.number}, F1={t.value:.4f}, params={t.params}")
        top_results.append({
            "rank": rank,
            "trial_number": t.number,
            "val_macro_f1": t.value,
            "params": t.params,
        })

    with open("best_params.json", "w") as f:
        json.dump(study_final.best_params, f, indent=2)
    with open("top_params.json", "w") as f:
        json.dump(top_results, f, indent=2)

    print("\nBest params saved to best_params.json")
    print(f"Top-{top_n} params saved to top_params.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallel hyperparameter tuning for BGP community model")
    parser.add_argument("--n-trials", type=int, default=200, help="Total number of trials")
    parser.add_argument("--epochs", type=int, default=400, help="Training epochs per trial")
    parser.add_argument("--top-n", type=int, default=5, help="Number of top configurations to output")
    parser.add_argument("--gpus", type=str, default="2",
                        help="Comma-separated GPU IDs (e.g., '0,1,2,3')")
    parser.add_argument("--n-jobs", type=int, default=None,
                        help="Number of parallel workers (default: number of GPUs)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Timeout in seconds for the entire optimization")
    parser.add_argument("--extended-search", action="store_true",
                        help="Use a wider hyperparameter search space")
    args = parser.parse_args()

    gpu_list = []
    if args.gpus.strip():
        gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]

    if args.n_jobs is None:
        args.n_jobs = max(1, len(gpu_list)) if gpu_list else 1

    run_parallel_optimization(
        n_trials=args.n_trials,
        search_epochs=args.epochs,
        top_n=args.top_n,
        gpu_ids=gpu_list,
        n_jobs=args.n_jobs,
        timeout=args.timeout,
        extended_search=args.extended_search,
    )
