"""
prepare_training_data.py
Prepare balanced training and test sets from organized community data.
Supports community-level or AS-disjoint (AS-level) initial test splitting;
both modes share the same label mapping, balancing, and saving flow.
Also supports specifying the target total number of training samples.
"""

import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
import warnings
warnings.filterwarnings('ignore')


MAPPING = {
    ("action", "pref"): ("ACTION", "PREF"),
    ("action", "prepend"): ("ACTION", "PREPEND"),
    ("action", "sel_ann"): ("ACTION", "ANNOUNCE"),
    ("action", "blackhole"): ("ACTION", "BLACKHOLE"),
    ("info", "rel"): ("INFO", "RELATION"),
    ("info", "asn"): ("INFO", "RELATION"),
    ("info", "IXP"): ("INFO", "GEO"),
    ("info", "fac"): ("INFO", "GEO"),
    ("info", "loc"): ("INFO", "GEO"),

    ("info", "origin"): ("INFO", "RELATION"),
}

REQUIRED_COLS = ['community', 'on_path_count_sum', 'off_path_count_sum',
                 'on_path_set', 'off_path_set']

DEFAULT_NUM_PATHS = 128


def parse_path_set(path_set_str: str) -> Set[str]:
    if pd.isna(path_set_str) or not path_set_str:
        return set()
    paths = [p.strip() for p in path_set_str.split('|') if p.strip()]
    return set(paths)


def serialize_path_set(path_set: Set[str]) -> str:
    return '|'.join(sorted(path_set)) if path_set else ''


def parse_as_from_community(community: str) -> str:
    """Extract the defining AS from a community string of the form 'AS:value'."""
    s = str(community).strip()
    if ':' in s:
        return s.split(':', 1)[0].strip()
    return s


def load_and_merge_communities(input_dir: str, verbose: bool = True) -> pd.DataFrame:
    file_categories = {}
    all_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.endswith('.csv'):
                full_path = os.path.join(root, f)
                rel_path = os.path.relpath(full_path, input_dir)
                parts = rel_path.split(os.sep)
                if len(parts) >= 2:
                    cat1 = parts[-2]
                    cat2 = parts[-1].replace('.csv', '')
                else:
                    cat1 = 'unknown'
                    cat2 = 'unknown'
                file_categories[full_path] = (cat1, cat2)
                all_files.append(full_path)

    if verbose:
        print(f"Found {len(all_files)} CSV files.")
        print(f"Categories: {set(file_categories.values())}")

    merged = {}
    community_categories = defaultdict(set)

    for file_path in all_files:
        print('Processing.', file_path)
        cat1, cat2 = file_categories[file_path]
        df = pd.read_csv(file_path)
        for col in REQUIRED_COLS:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' missing in {file_path}")
        for _, row in df.iterrows():
            comm = str(row['community']).strip()
            if comm not in merged:
                merged[comm] = {
                    'community': comm,
                    'on_path_set': set(),
                    'off_path_set': set(),
                }
            merged[comm]['on_path_set'].update(parse_path_set(row['on_path_set']))
            merged[comm]['off_path_set'].update(parse_path_set(row['off_path_set']))
            community_categories[comm].add((cat1, cat2))

    result_rows = []
    for comm, data in merged.items():
        on_set = data['on_path_set']
        off_set = data['off_path_set']
        result_rows.append({
            'community': comm,
            'as': parse_as_from_community(comm),
            'on_path_count_sum': len(on_set),
            'off_path_count_sum': len(off_set),
            'on_path_set': serialize_path_set(on_set),
            'off_path_set': serialize_path_set(off_set)
        })
    df_merged = pd.DataFrame(result_rows)

    if verbose:
        print(f"Merged data: {len(df_merged)} unique communities.")
        conflicts = {comm: cats for comm, cats in community_categories.items() if len(cats) > 1}
        if conflicts:
            print("\nWARNING: Communities appearing in multiple categories:")
            for comm, cats in list(conflicts.items())[:10]:
                print(f"  {comm} -> {cats}")
            if len(conflicts) > 10:
                print(f"  ... and {len(conflicts)-10} more.")
        else:
            print("No multi category communities found.")
    return df_merged


def load_label_mapping(label_file: str) -> Dict[str, Tuple[str, str]]:
    df = pd.read_csv(label_file)
    required = ['community', 'category_1', 'category_2']
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Label file missing column: {col}")
    mapping = {}
    for _, row in df.iterrows():
        comm = str(row['community']).strip()
        cat1 = str(row['category_1']).strip()
        cat2 = str(row['category_2']).strip()
        mapping[comm] = (cat1, cat2)
    return mapping


def add_categories(df: pd.DataFrame, label_mapping: Dict[str, Tuple[str, str]],
                   mapping_table: Dict[Tuple[str, str], Tuple[str, str]]) -> pd.DataFrame:
    main_cats = []
    sub_cats = []
    original_cats = []      # original fine-grained category (e.g., "action/pref")
    original_cat1 = []      # original first-level category (e.g., "action")
    missing = []
    for comm in df['community']:
        orig = label_mapping.get(comm)
        if orig is None:
            missing.append(comm)
            main_cats.append('UNKNOWN')
            sub_cats.append('UNKNOWN')
            original_cats.append('UNKNOWN')
            original_cat1.append('UNKNOWN')
            continue
        coarse = mapping_table.get(orig)
        if coarse is None:
            raise ValueError(f"No mapping for original category {orig} of community {comm}")
        main_cats.append(coarse[0])
        sub_cats.append(coarse[1])
        original_cats.append(f"{orig[0]}/{orig[1]}")
        original_cat1.append(orig[0])
    if missing:
        print(f"Warning: {len(missing)} communities not found in label mapping: {missing[:5]}...")
    df['main_category'] = main_cats
    df['sub_category'] = sub_cats
    df['original_category'] = original_cats
    df['original_category_1'] = original_cat1
    return df


def print_original_category_stats(merged_df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Print statistics for the original 10 categories (total, train, test)."""
    all_cats = sorted(merged_df[merged_df['original_category'] != 'UNKNOWN']['original_category'].unique())
    print("\nStatistics for the original 10 categories (total -> train -> test):")
    print(f"{'Original category':<20} {'Total':>8} {'Train':>8} {'Test':>8}")
    for cat in all_cats:
        total = len(merged_df[merged_df['original_category'] == cat])
        train_cnt = len(train_df[train_df['original_category'] == cat])
        test_cnt = len(test_df[test_df['original_category'] == cat])
        print(f"{cat:<20} {total:>8} {train_cnt:>8} {test_cnt:>8}")


def split_by_community(df: pd.DataFrame, test_ratio: float = 0.2, random_seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    communities = df['community'].unique()
    random.seed(random_seed)
    random.shuffle(communities)
    n_test = int(len(communities) * test_ratio)
    test_comms = set(communities[:n_test])
    train_comms = set(communities[n_test:])
    train_df = df[df['community'].isin(train_comms)].copy()
    test_df = df[df['community'].isin(test_comms)].copy()
    print(f"Split: {len(train_df)} training communities, {len(test_df)} test communities.")
    return train_df, test_df


def split_by_as(df: pd.DataFrame, test_ratio: float = 0.2,
                random_seed: int = 42, num_bins: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """AS-disjoint train/test split.

    Groups communities by their defining AS (the 'as' column derived from the
    'AS:value' community prefix). ASes are binned by community count
    (size-stratified) and each bin independently contributes ~`test_ratio` of
    its communities to the test set, so no AS appears in both train and test
    while the community test ratio stays close to `test_ratio`.
    """
    as_to_communities: Dict[str, List[str]] = defaultdict(list)
    for as_id, comm in zip(df['as'], df['community']):
        as_to_communities[str(as_id)].append(str(comm))
    as_to_communities = dict(as_to_communities)

    rng = random.Random(random_seed)
    as_sizes = {a: len(cs) for a, cs in as_to_communities.items()}
    sorted_as = sorted(as_sizes.keys(), key=lambda a: as_sizes[a])
    n = len(sorted_as)
    if n == 0:
        return df.iloc[0:0].copy(), df.iloc[0:0].copy()

    bins: List[List[str]] = [[] for _ in range(num_bins)]
    for i, a in enumerate(sorted_as):
        bin_idx = min(i * num_bins // n, num_bins - 1)
        bins[bin_idx].append(a)

    train_comms: Set[str] = set()
    test_comms: Set[str] = set()

    for bin_as_list in bins:
        rng.shuffle(bin_as_list)
        total_in_bin = sum(as_sizes[a] for a in bin_as_list)
        target_test = total_in_bin * test_ratio
        current_test = 0
        for a in bin_as_list:
            if current_test < target_test:
                test_comms.update(as_to_communities[a])
                current_test += as_sizes[a]
            else:
                train_comms.update(as_to_communities[a])

    train_df = df[df['community'].isin(train_comms)].copy()
    test_df = df[df['community'].isin(test_comms)].copy()

    train_as = set(train_df['as'].unique())
    test_as = set(test_df['as'].unique())
    overlap = train_as & test_as
    if overlap:
        raise RuntimeError(f"AS overlap detected: {sorted(overlap)[:5]} ...")

    print(f"Split: {len(train_df)} training communities, {len(test_df)} test communities "
          f"(AS-disjoint). AS train/test = {len(train_as)}/{len(test_as)}.")
    return train_df, test_df


def print_category_counts(df: pd.DataFrame, name: str):
    """Print original category counts for a dataset."""
    print(f"\n{name} - Original category counts:")
    # Binary class counts
    binary_counts = df['main_category'].value_counts()
    print("  Binary classes (main_category):")
    for cat, cnt in binary_counts.items():
        print(f"    {cat}: {cnt}")
    # Multi-class counts
    multi_counts = df.groupby(['main_category', 'sub_category']).size()
    print("  Multi-class (main_category / sub_category):")
    for (main, sub), cnt in multi_counts.items():
        print(f"    {main}/{sub}: {cnt}")


def random_sample_paths(path_set_str: str, max_paths: int) -> str:
    if pd.isna(path_set_str) or not path_set_str:
        return ''
    paths = [p for p in path_set_str.split('|') if p.strip()]
    if len(paths) <= max_paths:
        return path_set_str
    selected = random.sample(paths, max_paths)
    return '|'.join(selected)


def expand_subcategory(sub_df: pd.DataFrame, target_size: int,
                       max_paths: int = DEFAULT_NUM_PATHS) -> pd.DataFrame:
    current_size = len(sub_df)
    if current_size >= target_size:
        return sub_df

    needed = target_size - current_size
    expandable = sub_df[
        (sub_df['on_path_count_sum'] > max_paths) &
        (sub_df['off_path_count_sum'] > max_paths)
    ]
    if len(expandable) == 0:
        print(f"  Warning: Cannot expand subcategory '{sub_df.iloc[0]['sub_category']}' "
              f"from {current_size} to {target_size} – no sample has >{max_paths} paths. "
              "Keeping original size.")
        return sub_df

    new_rows = []
    for _ in range(needed):
        template = expandable.sample(1).iloc[0]
        new_row = template.copy()
        new_row['on_path_set'] = random_sample_paths(template['on_path_set'], max_paths)
        new_row['off_path_set'] = random_sample_paths(template['off_path_set'], max_paths)
        new_rows.append(new_row)

    expanded_df = pd.concat([sub_df, pd.DataFrame(new_rows)], ignore_index=True)
    print(f"  Expanded subcategory '{sub_df.iloc[0]['sub_category']}' "
          f"from {current_size} to {len(expanded_df)} samples.")
    return expanded_df


def balance_dataset(train_df: pd.DataFrame,
                    max_paths: int = DEFAULT_NUM_PATHS,
                    target_total: Optional[int] = None,
                    random_seed: int = 42) -> pd.DataFrame:
    random.seed(random_seed)
    np.random.seed(random_seed)

    main_counts = train_df.groupby('main_category').size()
    target_main = max(main_counts['ACTION'], main_counts['INFO'])
    print(f"\nBalancing main categories: target {target_main} per main category.")

    balanced_dfs = []
    for main_cat in ['ACTION', 'INFO']:
        cat_df = train_df[train_df['main_category'] == main_cat].copy()
        current_main = len(cat_df)
        if current_main < target_main:
            sub_counts = cat_df.groupby('sub_category').size().to_dict()
            total_subs = len(sub_counts)
            max_sub = max(sub_counts.values()) if sub_counts else 0
            target_sub = max(max_sub, target_main // total_subs + 1)
            expanded_subs = []
            for sub_cat, cnt in sub_counts.items():
                sub_df = cat_df[cat_df['sub_category'] == sub_cat]
                if cnt < target_sub:
                    sub_df = expand_subcategory(sub_df, target_sub, max_paths)
                expanded_subs.append(sub_df)
            balanced_cat = pd.concat(expanded_subs, ignore_index=True)
            if len(balanced_cat) < target_main:
                print(f"  Warning: Main category '{main_cat}' could only be expanded "
                      f"to {len(balanced_cat)} samples (target {target_main}).")
            else:
                if len(balanced_cat) > target_main:
                    balanced_cat = balanced_cat.sample(n=target_main, random_state=random_seed)
            balanced_dfs.append(balanced_cat)
        else:
            if current_main > target_main:
                cat_df = cat_df.sample(n=target_main, random_state=random_seed)
            balanced_dfs.append(cat_df)

    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    print(f"After main-category balancing: {len(balanced_df)} samples.")

    if target_total is not None:
        if len(balanced_df) > target_total:
            balanced_df = balanced_df.sample(n=target_total, random_state=random_seed)
            print(f"Downsampled to target total of {target_total} samples.")
        elif len(balanced_df) < target_total:
            print(f"Warning: Balanced dataset has only {len(balanced_df)} samples, "
                  f"which is less than target_total={target_total}. No upsampling performed.")
        else:
            print(f"Balanced dataset already matches target_total={target_total}.")

    print(f"Final training set size: {len(balanced_df)}")
    print("Category counts after balancing:")
    for (main, sub), cnt in balanced_df.groupby(['main_category', 'sub_category']).size().items():
        print(f"  {main}/{sub}: {cnt}")
    return balanced_df


def save_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    column_order = ['community', 'on_path_count_sum', 'off_path_count_sum',
                    'on_path_set', 'off_path_set']
    for col in column_order:
        if col not in train_df.columns:
            raise ValueError(f"Column '{col}' missing in training data")
        if col not in test_df.columns:
            raise ValueError(f"Column '{col}' missing in test data")

    train_path = os.path.join(output_dir, 'train.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    train_df[column_order].to_csv(train_path, index=False)
    test_df[column_order].to_csv(test_path, index=False)
    print(f"\nSaved training set ({len(train_df)} rows) to {train_path}")
    print(f"Saved test set ({len(test_df)} rows) to {test_path}")

    # Save label files with classification information
    label_columns = ['community', 'original_category_1', 'sub_category', 'original_category']
    # Rename columns to match the requested output: level1, level2, level3
    train_labels = train_df[label_columns].copy()
    test_labels = test_df[label_columns].copy()
    train_labels.columns = ['community', 'category_1', 'category_2_six', 'category_3_ten']
    test_labels.columns = ['community', 'category_1', 'category_2_six', 'category_3_ten']

    train_label_path = os.path.join(output_dir, 'train_labels.csv')
    test_label_path = os.path.join(output_dir, 'test_labels.csv')
    train_labels.to_csv(train_label_path, index=False)
    test_labels.to_csv(test_label_path, index=False)
    print(f"Saved training labels ({len(train_labels)} rows) to {train_label_path}")
    print(f"Saved test labels ({len(test_labels)} rows) to {test_label_path}")


def main():
    parser = argparse.ArgumentParser(description='Prepare balanced training/test sets from organized community data.')
    parser.add_argument('--input_dir', required=True,
                        help='Directory containing CSV files organized as {cat1}/{cat2}.csv')
    parser.add_argument('--label_file', required=True,
                        help='Label CSV with columns community, category1, category2')
    parser.add_argument('--output_dir', required=True,
                        help='Directory to save train.csv and test.csv')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                        help='Fraction of communities for test set')
    parser.add_argument('--split_mode', choices=['community', 'as_disjoint'],
                        default='community',
                        help='Initial split method: "community" (random community-level) '
                             'or "as_disjoint" (AS-level, no AS overlap)')
    parser.add_argument('--num_bins', type=int, default=5,
                        help='Number of size bins for AS-disjoint stratified split '
                             '(only used with --split_mode as_disjoint)')
    parser.add_argument('--max_paths', type=int, default=128,
                        help='Number of paths to subsample for augmentation (when original has more)')
    parser.add_argument('--target_total', type=int, default=None,
                        help='Desired total number of training samples (optional)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    args = parser.parse_args()

    print("=" * 60)
    print("PREPARING TRAINING DATA")
    print("=" * 60)

    print("\n[1/5] Merging communities from input directory...")
    merged_df = load_and_merge_communities(args.input_dir, verbose=True)
    if merged_df.empty:
        print("No data found. Exiting.")
        sys.exit(1)

    print("\n[2/5] Loading label mapping and adding categories...")
    label_map = load_label_mapping(args.label_file)
    merged_df = add_categories(merged_df, label_map, MAPPING)
    merged_df = merged_df[merged_df['main_category'] != 'UNKNOWN']
    print(f"Remaining communities after category mapping: {len(merged_df)}")

    if args.split_mode == 'community':
        print("\n[3/5] Splitting into train/test (community-level)...")
        train_df, test_df = split_by_community(merged_df, args.test_ratio, args.seed)
    else:
        print("\n[3/5] Splitting into train/test (AS-level, AS-disjoint)...")
        train_df, test_df = split_by_as(merged_df, args.test_ratio, args.seed, args.num_bins)

    print_original_category_stats(merged_df, train_df, test_df)

    # Print original category counts for training and test sets (before any balancing)
    print_category_counts(train_df, "Training set (original, before balancing)")
    print_category_counts(test_df, "Test set (original, never balanced)")

    print("\n[4/5] Balancing training set (using path subsampling)...")
    balanced_train = balance_dataset(
        train_df,
        max_paths=args.max_paths,
        target_total=args.target_total,
        random_seed=args.seed
    )

    print("\n[5/5] Saving datasets...")
    save_datasets(balanced_train, test_df, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()


# python prepare_training_data.py --input_dir ./organized --label_file ../data/label.csv --output_dir ./train_test_data --test_ratio 0.15 --target_total 5000 --max_paths 128