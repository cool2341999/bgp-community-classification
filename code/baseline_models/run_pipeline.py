"""
run_pipeline.py
Complete pipeline for BGP community classification.
Supports binary/multi-class, feature ablation, model selection, and
train/val/test split. Features are cached per input file for reuse.

Features:
  - Multi-seed training (`--seeds 42,43,44`).
  - Optional external test set (`--ext-community-data`, `--ext-as-relationship`,
    `--ext-metadata`), evaluated automatically at end of training.
  - Metrics aggregated across seeds and written as
    metric,group,class,mean,std per model.
  - Ablation also runs across all seeds and aggregates per-config.

PyTorch models and Focal Loss have been removed entirely.
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime
import hashlib

from feature_extractor import BGPCommunityFeatureExtractor
from model_trainer import BGPModelTrainer, aggregate_metric_records
from test_analyzer import BGPTestAnalyzer


def get_cache_dir(base_dir, community_data_path):
    """Generate a unique cache directory name based on the input file path."""
    file_hash = hashlib.md5(community_data_path.encode()).hexdigest()[:8]
    base_name = os.path.splitext(os.path.basename(community_data_path))[0]
    return os.path.join(base_dir, f'cache_{base_name}_{file_hash}')


def parse_seeds(seeds_arg) -> list:
    """Parse '--seeds' argument into a list of ints."""
    if seeds_arg is None:
        return [42]
    if isinstance(seeds_arg, str):
        return [int(s.strip()) for s in seeds_arg.split(',') if s.strip()]
    return list(seeds_arg)


def load_or_extract_features(community_data_path, as_relationship_path, metadata_path,
                             label_type, normalization, feature_groups, weighted_triples,
                             cache_dir, force_recompute=False):
    """Load cached features or extract and cache them."""
    if feature_groups == 'all':
        feature_groups = None
    elif isinstance(feature_groups, str) and feature_groups != 'all':
        feature_groups = feature_groups.split(',')

    os.makedirs(cache_dir, exist_ok=True)
    cache_norm = os.path.join(cache_dir, 'features_normalized.csv')
    cache_unnorm = os.path.join(cache_dir, 'features_unnormalized.csv')
    cache_labels = os.path.join(cache_dir, 'labels.csv')
    cache_info = os.path.join(cache_dir, 'feature_info.json')

    if not force_recompute and os.path.exists(cache_norm) and os.path.exists(cache_labels):
        print(f"Loading cached features from {cache_dir}")
        features_df = pd.read_csv(cache_norm)
        labels = pd.read_csv(cache_labels).values.flatten()
        features_unnorm = (pd.read_csv(cache_unnorm)
                           if os.path.exists(cache_unnorm) else None)
        return features_df, features_unnorm, labels

    print("Extracting features (caching enabled)...")
    extractor = BGPCommunityFeatureExtractor(
        community_data_path, as_relationship_path, metadata_path,
        normalization_method=normalization,
        feature_groups=feature_groups,
        use_weighted_triples=weighted_triples)
    features_df, features_unnorm, labels = extractor.extract_all_features(label_type=label_type)
    features_df.to_csv(cache_norm, index=False)
    if features_unnorm is not None:
        features_unnorm.to_csv(cache_unnorm, index=False)
    pd.DataFrame(labels, columns=['label']).to_csv(cache_labels, index=False)
    info = {
        'num_samples': int(features_df.shape[0]),
        'num_features': int(features_df.shape[1]),
        'feature_names': features_df.columns.tolist(),
        'label_type': label_type,
        'normalization': normalization,
        'feature_groups': feature_groups,
        'timestamp': datetime.now().isoformat()
    }
    with open(cache_info, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"Cached features to {cache_dir}")
    return features_df, features_unnorm, labels


def load_external_features(args):
    """Load external test features if --ext-* was provided, else (None, None)."""
    ext_path = getattr(args, 'ext_community_data', None)
    if not ext_path:
        return None, None

    ext_as = getattr(args, 'ext_as_relationship', None)
    ext_meta = getattr(args, 'ext_metadata', None)
    if not (ext_as and ext_meta):
        raise ValueError("--ext-as-relationship and --ext-metadata must be "
                         "provided together with --ext-community-data")

    ext_cache_dir = get_cache_dir(args.output_dir, ext_path)
    ext_features_df, _, ext_labels = load_or_extract_features(
        ext_path, ext_as, ext_meta,
        args.task_type, args.normalization, args.feature_groups,
        args.weighted_triples, ext_cache_dir, args.force_recompute)
    print(f"External test data: {ext_features_df.shape[0]} samples, "
          f"{ext_features_df.shape[1]} features")
    return ext_features_df, ext_labels


def resolve_exclude_columns(exclude_items, group_columns, all_columns):
    """Resolve ablation exclude items into a set of concrete feature columns.

    Each item may be either a feature-group name (expands to all columns in
    that group) or a single feature column name. Unknown items are reported
    and skipped.
    """
    cols_to_drop = set()
    for item in exclude_items:
        item = str(item).strip()
        if not item:
            continue
        if item in group_columns:
            cols_to_drop.update(group_columns[item])
        elif item in all_columns:
            cols_to_drop.add(item)
        else:
            print(f"  [WARNING] Unknown group/column '{item}' — skipped.")
    return cols_to_drop


# -----------------------------------------------------------------------------
# Training
# -----------------------------------------------------------------------------
def run_training(args):
    print("=" * 80)
    print("BGP COMMUNITY CLASSIFICATION - TRAINING")
    print(f"Task: {args.task_type} | Feature groups: {args.feature_groups} | "
          f"Models: {args.models}")
    print(f"Seeds: {args.seeds}")
    if args.ext_community_data:
        print(f"External test file: {args.ext_community_data}")
    print("=" * 80)

    # --- Training features ---
    cache_dir = get_cache_dir(args.output_dir, args.community_data)
    features_df, _, labels = load_or_extract_features(
        args.community_data, args.as_relationship, args.metadata,
        args.task_type, args.normalization, args.feature_groups,
        args.weighted_triples, cache_dir, args.force_recompute)
    print(f"Training data: {features_df.shape[0]} samples, "
          f"{features_df.shape[1]} features")

    # --- External test features (optional) ---
    ext_features_df, ext_labels = load_external_features(args)

    # --- Multi-seed training loop ---
    seeds = parse_seeds(args.seeds)
    all_records = []
    for seed in seeds:
        print(f"\n{'=' * 60}\nSeed {seed}\n{'=' * 60}")
        seed_dir = os.path.join(args.output_dir, f'seed_{seed}')
        os.makedirs(seed_dir, exist_ok=True)

        trainer = BGPModelTrainer(
            output_dir=seed_dir,
            task_type=args.task_type,
            class_weight_method=args.class_weight_method,
            seed=seed)

        trainer.train_and_evaluate(
            features_df.values, labels,
            train_val_test_split=(args.train_ratio, args.val_ratio, args.test_ratio),
            models_to_train=args.models,
            use_validation_early_stopping=True,
            X_ext=ext_features_df.values if ext_features_df is not None else None,
            y_ext=ext_labels if ext_labels is not None else None)

        trainer.save_results(feature_names=features_df.columns.tolist())
        all_records.extend(trainer.metric_records)

    # --- Cross-seed aggregation per model ---
    print("\n" + "=" * 80)
    print("AGGREGATED METRICS (mean / std across seeds)")
    print("=" * 80)
    for model_name in args.models:
        model_records = [r for r in all_records if r['model'] == model_name]
        if not model_records:
            continue
        out_csv = os.path.join(args.output_dir, f'aggregated_metrics_{model_name}.csv')
        print(f"\nModel: {model_name}")
        df = aggregate_metric_records(model_records, out_csv)
        if df is not None:
            print(df.to_string(index=False))

    print(f"\nTraining completed. All results saved to {args.output_dir}")


# -----------------------------------------------------------------------------
# Testing
# -----------------------------------------------------------------------------
def run_test(args):
    print("=" * 80)
    print("BGP COMMUNITY CLASSIFICATION - TESTING (multi-seed aggregation)")
    print("=" * 80)

    analyzer = BGPTestAnalyzer(models_dir=args.models_dir, task_type=args.task_type)
    records = analyzer.evaluate_all_seeds(
        seeds=parse_seeds(args.seeds),
        model_names=args.models)
    if not records:
        print("No records produced.")
        return

    os.makedirs(args.output_dir, exist_ok=True)
    for model_name in args.models:
        model_records = [r for r in records if r['model'] == model_name]
        if not model_records:
            continue
        out_csv = os.path.join(args.output_dir, f'aggregated_metrics_{model_name}.csv')
        print(f"\nModel: {model_name}")
        df = aggregate_metric_records(model_records, out_csv)
        if df is not None:
            print(df.to_string(index=False))

    print(f"\nTesting completed. Results saved to {args.output_dir}")


# -----------------------------------------------------------------------------
# Ablation
# -----------------------------------------------------------------------------
def run_ablation(args):
    """
    Run feature ablation. Each configuration trains models for every seed
    and produces an aggregated metrics CSV per model. This makes ablation
    results robust across random splits.
    """
    from feature_extractor import BGPCommunityFeatureExtractor

    all_groups = list(BGPCommunityFeatureExtractor.FEATURE_GROUPS.keys())
    seeds = parse_seeds(args.seeds)

    # --- Full features (all groups) ---
    cache_dir_full = get_cache_dir(args.output_dir, args.community_data)
    full_features_df, _, full_labels = load_or_extract_features(
        args.community_data, args.as_relationship, args.metadata,
        args.task_type, args.normalization, 'all',
        args.weighted_triples, cache_dir_full, args.force_recompute)

    # --- External test features (shared across all configs) ---
    ext_features_df, ext_labels = load_external_features(args)

    # --- Map feature groups to columns ---
    group_columns = {}
    all_columns = set(full_features_df.columns)
    for group in all_groups:
        expected = BGPCommunityFeatureExtractor.FEATURE_GROUPS[group]
        group_columns[group] = [col for col in expected if col in all_columns]

    # --- Build ablation configurations ---
    configs = []
    if args.ablation_config:
        with open(args.ablation_config, 'r') as f:
            custom_configs = json.load(f)
        for cfg in custom_configs:
            safe_name = cfg['name'].replace('/', '_').replace('\\', '_')
            if 'include' in cfg:
                # Keep only the listed groups / columns; drop everything else.
                include_items = [str(x).strip() for x in cfg['include']]
                keep_cols = set()
                for item in include_items:
                    if item in group_columns:
                        keep_cols.update(group_columns[item])
                    elif item in all_columns:
                        keep_cols.add(item)
                    else:
                        raise ValueError(
                            f"Ablation '{safe_name}' includes unknown "
                            f"group/column '{item}'. "
                            f"Valid groups: {sorted(all_groups)}.")
                exclude_list = sorted(all_columns - keep_cols)
            elif 'exclude' in cfg:
                # Items may be group names or single column names.
                exclude_list = [str(x).strip() for x in cfg['exclude']]
            else:
                raise ValueError(f"Ablation '{safe_name}' must define 'include' "
                                 f"or 'exclude'.")
            configs.append((safe_name, exclude_list))
    elif args.ablate_groups:
        exclude_list = [g.strip() for g in args.ablate_groups.split(',')]
        configs.append(('custom_ablation', exclude_list))
    else:
        for group in all_groups:
            configs.append((f'no_{group}', [group]))
        configs.insert(0, ('full', []))

    summary_rows = []

    for name, exclude_groups in configs:
        print(f"\n{'=' * 60}")
        print(f"Ablation: {name}")
        print(f"Excluding groups: {exclude_groups}")
        print(f"{'=' * 60}")

        cols_to_drop = resolve_exclude_columns(
            exclude_groups, group_columns, all_columns)
        if cols_to_drop:
            remaining_cols = [c for c in full_features_df.columns
                              if c not in cols_to_drop]
            sub_features = full_features_df[remaining_cols]
            print(f"Dropped {len(cols_to_drop)} columns, "
                  f"remaining {len(remaining_cols)} features.")
        else:
            remaining_cols = list(full_features_df.columns)
            sub_features = full_features_df
            print("Using all features (baseline).")

        if sub_features.shape[1] == 0:
            print(f"ERROR: ablation '{name}' has 0 features. Skipping.")
            continue

        out_dir = os.path.join(args.output_dir, name)
        os.makedirs(out_dir, exist_ok=True)

        # --- Multi-seed loop per ablation config ---
        config_records = []
        for seed in seeds:
            print(f"\n--- Seed {seed} ---")
            seed_dir = os.path.join(out_dir, f'seed_{seed}')
            os.makedirs(seed_dir, exist_ok=True)

            trainer = BGPModelTrainer(
                output_dir=seed_dir,
                task_type=args.task_type,
                class_weight_method=args.class_weight_method,
                seed=seed)

            # Subset external test features to the same columns as the
            # (possibly ablated) training features to avoid shape mismatch.
            if ext_features_df is not None:
                ext_cols = [c for c in remaining_cols
                            if c in ext_features_df.columns]
                X_ext = ext_features_df[ext_cols].values
            else:
                X_ext = None

            trainer.train_and_evaluate(
                sub_features.values, full_labels,
                train_val_test_split=(args.train_ratio, args.val_ratio, args.test_ratio),
                models_to_train=[args.base_model],
                use_validation_early_stopping=True,
                X_ext=X_ext,
                y_ext=ext_labels if ext_labels is not None else None)
            trainer.save_results(feature_names=sub_features.columns.tolist())
            config_records.extend(trainer.metric_records)

        # Aggregate per model across seeds
        for model_name in [args.base_model]:
            model_records = [r for r in config_records if r['model'] == model_name]
            if not model_records:
                continue
            out_csv = os.path.join(out_dir, f'aggregated_metrics_{model_name}.csv')
            df = aggregate_metric_records(model_records, out_csv)
            if df is None:
                continue

            if args.task_type == 'binary':
                primary, ext_primary = 'macro_f1', 'ext_macro_f1'
            else:
                primary, ext_primary = 'weighted_f1', 'ext_weighted_f1'

            for metric_name in (primary, ext_primary):
                row = df[(df['metric'] == metric_name) & (df['group'] == 'overall')]
                if not row.empty:
                    summary_rows.append({
                        'ablation': name,
                        'model': model_name,
                        'metric': metric_name,
                        'mean': float(row.iloc[0]['mean']),
                        'std': float(row.iloc[0]['std']),
                    })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(args.output_dir, 'ablation_summary.csv')
        summary_df.to_csv(summary_path, index=False)
        print(f"\nAblation summary saved to {summary_path}")
        print(summary_df.to_string(index=False))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='BGP Community Classification Pipeline')
    subparsers = parser.add_subparsers(dest='command', help='Subcommand')

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--community-data', required=True, help='Community CSV file')
    common.add_argument('--as-relationship', required=True, help='AS relationship file')
    common.add_argument('--metadata', required=True, help='Metadata CSV')
    common.add_argument('--task-type', choices=['binary', 'multiclass'], default='binary')
    common.add_argument('--feature-groups', default='all',
                        help='Comma-separated list or "all"')
    common.add_argument('--normalization', default='standard',
                        choices=['standard', 'robust', 'minmax', 'quantile', 'none'])
    common.add_argument('--weighted-triples', action='store_true', default=True)
    common.add_argument('--output-dir', default='./trained_models')

    # --- train ---
    train_parser = subparsers.add_parser('train', parents=[common])
    train_parser.add_argument('--models', nargs='+',
                              default=['logistic_regression', 'random_forest',
                                       'xgboost', 'mlp_sklearn'])
    train_parser.add_argument('--train-ratio', type=float, default=0.7)
    train_parser.add_argument('--val-ratio', type=float, default=0.15)
    train_parser.add_argument('--test-ratio', type=float, default=0.15)
    train_parser.add_argument('--force-recompute', action='store_true')
    train_parser.add_argument('--class-weight-method', type=str, default='balanced',
                              choices=['balanced', 'inverse_frequency', 'none'])
    train_parser.add_argument('--seeds', type=str, default='42',
                              help='Comma-separated seeds, e.g. "42,43,44"')
    train_parser.add_argument('--ext-community-data', type=str, default=None,
                              help='Optional external test community CSV')
    train_parser.add_argument('--ext-as-relationship', type=str, default=None,
                              help='Optional external AS relationship file')
    train_parser.add_argument('--ext-metadata', type=str, default=None,
                              help='Optional external metadata CSV')

    # --- test ---
    test_parser = subparsers.add_parser('test', parents=[common])
    test_parser.add_argument('--models-dir', default='./trained_models')
    test_parser.add_argument('--models', nargs='+',
                             default=['logistic_regression', 'random_forest',
                                      'xgboost', 'mlp_sklearn'])
    test_parser.add_argument('--seeds', type=str, default='42',
                             help='Comma-separated seeds used at training time')

    # --- ablate ---
    ablation_parser = subparsers.add_parser('ablate', parents=[common])
    ablation_parser.add_argument('--base-model', default='logistic_regression')
    ablation_parser.add_argument('--train-ratio', type=float, default=0.7)
    ablation_parser.add_argument('--val-ratio', type=float, default=0.15)
    ablation_parser.add_argument('--test-ratio', type=float, default=0.15)
    ablation_parser.add_argument('--force-recompute', action='store_true')
    ablation_parser.add_argument('--class-weight-method', type=str, default='balanced',
                                 choices=['balanced', 'inverse_frequency', 'none'])
    ablation_parser.add_argument('--seeds', type=str, default='42',
                                 help='Comma-separated seeds, e.g. "42,43,44"')
    ablation_parser.add_argument('--ablation-config', type=str, default=None,
                                 help='JSON file with ablation configurations '
                                      '(supports "include" and "exclude")')
    ablation_parser.add_argument('--ablate-groups', type=str, default=None,
                                 help='Comma-separated feature groups to exclude')
    ablation_parser.add_argument('--ext-community-data', type=str, default=None,
                                 help='Optional external test community CSV')
    ablation_parser.add_argument('--ext-as-relationship', type=str, default=None,
                                 help='Optional external AS relationship file')
    ablation_parser.add_argument('--ext-metadata', type=str, default=None,
                                 help='Optional external metadata CSV')

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.feature_groups == 'all':
        args.feature_groups = None
    else:
        args.feature_groups = args.feature_groups.split(',')

    if args.command == 'train':
        run_training(args)
    elif args.command == 'test':
        run_test(args)
    elif args.command == 'ablate':
        run_ablation(args)


if __name__ == '__main__':
    main()