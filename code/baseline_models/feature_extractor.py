"""
feature_extractor.py
Extracts features from BGP community data, AS relationships, and metadata.
Supports feature group selection for ablation studies.

Notes:
  - off_path_triples has been fully REMOVED (both its feature group definition
    and its extraction logic). Enabling 'on_path_triples' no longer adds any
    off-path triple columns.
  - The 'categorical' branch that used to add category_1/2/3 has been removed.
    Those columns are the label source and must never enter features.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from collections import Counter, defaultdict
import re
from sklearn.preprocessing import (LabelEncoder, StandardScaler, RobustScaler,
                                   MinMaxScaler, QuantileTransformer)
import warnings
warnings.filterwarnings('ignore')
import csv
csv.field_size_limit(1000 * 1024 * 1024)


class BGPCommunityFeatureExtractor:
    """
    Extract features for BGP communities.
    Feature groups can be selectively enabled/disabled for ablation.
    """

    # Columns that are the label source. They must NEVER appear in the
    # feature DataFrame. category_1/2/3 are read only inside extract_labels().
    LEAKAGE_COLUMNS = {'category_1', 'category_2', 'category_3'}

    # Feature groups. off_path_triples and categorical are intentionally absent.
    FEATURE_GROUPS = {
        'basic': ['on_path_count', 'off_path_count', 'total_paths', 'on_path_ratio'],
        'path_len': ['avg_on_path_length', 'std_on_path_length',
                     'avg_off_path_length', 'std_off_path_length'],
        'diversity': ['unique_as_on_path', 'unique_as_off_path', 'as_overlap'],
        'position': ['avg_position_on_path', 'std_position_on_path'],
        'relationship_ratios': [
            'on_path_peer_ratio', 'on_path_provider_ratio', 'on_path_customer_ratio',
            'off_path_peer_ratio', 'off_path_provider_ratio', 'off_path_customer_ratio'
        ],
        'on_path_triples': [
            'on_uphill_start', 'on_uphill_process', 'on_uphill_peak', 'on_uphill_end',
            'on_peak_start', 'on_peak_through', 'on_peak_end', 'on_peak_leave',
            'on_downhill_process', 'on_downhill_start', 'on_downhill_end', 'on_others'
        ],
        'as_metadata': ['as_rank', 'degree_provider', 'degree_peer', 'degree_customer',
                        'total_degree', 'number_prefixes', 'number_addresses'],
    }

    def __init__(self,
                 community_data_path: str,
                 as_relationship_path: str,
                 community_metadata_path: str,
                 normalization_method: str = 'standard',
                 feature_groups: Optional[List[str]] = None,
                 use_weighted_triples: bool = True):
        """
        Args:
            community_data_path: Path to community CSV.
            as_relationship_path: Path to AS relationship file (| separated).
            community_metadata_path: Path to metadata CSV.
            normalization_method: 'standard', 'robust', 'minmax', 'quantile', 'none'.
            feature_groups: List of feature groups to include. None = all groups.
            use_weighted_triples: If True, use occurrence counts for triple features.
        """
        self.normalization_method = normalization_method
        self.normalizer = None
        self.use_weighted_triples = use_weighted_triples

        # Restrict enabled groups to those actually defined in FEATURE_GROUPS.
        # This guarantees that stale or unknown group names (e.g. 'off_path_triples')
        # cannot slip through.
        if feature_groups is None:
            self.feature_groups = list(self.FEATURE_GROUPS.keys())
        else:
            valid = set(self.FEATURE_GROUPS.keys())
            invalid = [g for g in feature_groups if g not in valid]
            if invalid:
                print(f"WARNING: ignoring unknown/removed feature groups: {invalid}")
            self.feature_groups = [g for g in feature_groups if g in valid]

        # Load data
        self.community_data = pd.read_csv(
            community_data_path, encoding='utf-8', engine='python',
            on_bad_lines='skip')
        self.as_relationship = pd.read_csv(
            as_relationship_path,
            names=['as1', 'as2', 'relationship', 'source'],
            sep='|', encoding='utf-8', on_bad_lines='skip')
        self.community_metadata = pd.read_csv(
            community_metadata_path, encoding='utf-8', on_bad_lines='skip')

        # Caches
        self._parse_path_cache = {}
        self._preprocess_data()

    # -------------------------------------------------------------------------
    # Path parsing helpers
    # -------------------------------------------------------------------------
    def _remove_consecutive_duplicates(self, path):
        if not path:
            return path
        cleaned = [path[0]]
        for i in range(1, len(path)):
            if path[i] != path[i - 1]:
                cleaned.append(path[i])
        return cleaned

    def clean_and_parse_paths(self, path_set_str):
        """Parse a '|' separated set of paths, remove curly braces, reverse
        order, remove consecutive duplicates."""
        if pd.isna(path_set_str) or not path_set_str:
            return []
        paths = []
        for path in str(path_set_str).split('|'):
            if not path.strip():
                continue
            cleaned = re.sub(r'\{[^}]*\}', '', path)
            cleaned = ' '.join(cleaned.split())
            if cleaned:
                try:
                    path_list = list(map(int, cleaned.split()))
                    path_list = self._remove_consecutive_duplicates(path_list)
                    path_list = path_list[::-1]
                    paths.append(path_list)
                except ValueError:
                    pass
        return paths

    def _preprocess_data(self):
        """Parse paths and build relationship mapping and metadata cache."""
        self.community_data['on_path_list'] = (
            self.community_data['on_path_set'].apply(self.clean_and_parse_paths))
        self.community_data['off_path_list'] = (
            self.community_data['off_path_set'].apply(self.clean_and_parse_paths))

        # AS relationship dict
        self.as_relationship_dict = {}
        for _, row in self.as_relationship.iterrows():
            as1, as2, rel = row['as1'], row['as2'], row['relationship']
            if rel == 0:
                self.as_relationship_dict[(as1, as2)] = 'peer'
                self.as_relationship_dict[(as2, as1)] = 'peer'
            elif rel == -1:
                self.as_relationship_dict[(as1, as2)] = 'p2c'
                self.as_relationship_dict[(as2, as1)] = 'c2p'
            elif rel == 1:
                self.as_relationship_dict[(as1, as2)] = 'c2p'
                self.as_relationship_dict[(as2, as1)] = 'p2c'

        # Metadata cache. NOTE: category_1/2/3 are NOT cached here -- they are
        # the label source and must not leak into feature computation.
        self.community_metadata['as_number'] = (
            self.community_metadata['as_number_x'].fillna(
                self.community_metadata['as_number_y']))
        self.as_metadata_cache = {}
        for _, row in self.community_metadata.iterrows():
            asn = row['as_number']
            if pd.notna(asn):
                self.as_metadata_cache[asn] = {
                    'degree_provider': (row['degree_provider']
                                        if pd.notna(row['degree_provider']) else 0),
                    'degree_peer': (row['degree_peer']
                                    if pd.notna(row['degree_peer']) else 0),
                    'degree_customer': (row['degree_customer']
                                        if pd.notna(row['degree_customer']) else 0),
                    'rank': row['rank'] if pd.notna(row['rank']) else 10000,
                    'number_prefixes': (row['numberPrefixes']
                                        if pd.notna(row['numberPrefixes']) else 0),
                    'number_addresses': (row['numberAddresses']
                                         if pd.notna(row['numberAddresses']) else 0),
                }

    def _get_edge_relationship(self, prev_as, curr_as):
        key = (int(prev_as), int(curr_as))
        return self.as_relationship_dict.get(key, 'unknown')

    # -------------------------------------------------------------------------
    # On-path triple classification
    # -------------------------------------------------------------------------
    def _classify_on_path_relationship(self, rel_combo):
        if 'unknown' in rel_combo:
            return 'others'
        valley_free_violations = ['p2c-c2p', 'peer-c2p', 'peer-peer']
        if rel_combo in valley_free_violations:
            return 'others'
        mapping = {
            'start-c2p': 'uphill_start',
            'c2p-c2p': 'uphill_process',
            'c2p-peer': 'uphill_peak',
            'c2p-end': 'uphill_end',
            'start-peer': 'peak_start',
            'c2p-p2c': 'peak_through',
            'peer-end': 'peak_end',
            'peer-p2c': 'peak_leave',
            'p2c-p2c': 'downhill_process',
            'start-p2c': 'downhill_start',
            'p2c-end': 'downhill_end',
        }
        return mapping.get(rel_combo, 'others')

    def _analyze_on_path_enhanced(self, community_as, on_paths):
        triple_counts = defaultdict(int)
        for path in on_paths:
            if len(path) < 2:
                continue
            path = [int(asn) for asn in path]
            target_as = int(community_as)
            if target_as not in path:
                continue
            idx = path.index(target_as)
            prev_as = path[idx - 1] if idx > 0 else None
            prev_rel = (self._get_edge_relationship(prev_as, target_as)
                        if prev_as is not None else 'start')
            next_as = path[idx + 1] if idx < len(path) - 1 else None
            next_rel = (self._get_edge_relationship(target_as, next_as)
                        if next_as is not None else 'end')
            if prev_as is not None and next_as is not None:
                triple_key = f"{prev_as}-{target_as}-{next_as}"
                rel_combo = f"{prev_rel}-{next_rel}"
            elif prev_as is not None:
                triple_key = f"{prev_as}-{target_as}-END"
                rel_combo = f"{prev_rel}-end"
            elif next_as is not None:
                triple_key = f"START-{target_as}-{next_as}"
                rel_combo = f"start-{next_rel}"
            else:
                triple_key = f"START-{target_as}-END"
                rel_combo = "start-end"
            triple_counts[(triple_key, rel_combo)] += 1
        return triple_counts

    def _extract_on_path_features(self, triple_counts):
        feature_counts = defaultdict(int)
        categories = ['uphill_start', 'uphill_process', 'uphill_peak', 'uphill_end',
                      'peak_start', 'peak_through', 'peak_end', 'peak_leave',
                      'downhill_process', 'downhill_start', 'downhill_end']
        for cat in categories:
            feature_counts[f'on_{cat}'] = 0
        feature_counts['on_others'] = 0
        for (_, rel_combo), count in triple_counts.items():
            cat = self._classify_on_path_relationship(rel_combo)
            inc = count if self.use_weighted_triples else 1
            if cat == 'others':
                feature_counts['on_others'] += inc
            else:
                feature_counts[f'on_{cat}'] += inc
        return dict(feature_counts)

    # -------------------------------------------------------------------------
    # Path parsing with caching
    # -------------------------------------------------------------------------
    def _parse_path_optimized(self, path_tuple):
        if path_tuple in self._parse_path_cache:
            return self._parse_path_cache[path_tuple]
        path = list(path_tuple)
        if not path:
            result = {'path_length': 0, 'unique_as_count': 0,
                      'relationship_types': [], 'path_entropy': 0,
                      'avg_degree': 0, 'max_degree': 0, 'tier1_count': 0}
            self._parse_path_cache[path_tuple] = result
            return result
        path_length = len(path)
        unique_as_count = len(set(path))
        relationships = []
        for i in range(path_length - 1):
            rel = self.as_relationship_dict.get((path[i], path[i + 1]), None)
            if rel is not None:
                relationships.append(rel)
        as_counter = Counter(path)
        probs = [c / path_length for c in as_counter.values()]
        path_entropy = -sum(p * np.log(p) for p in probs if p > 0)
        as_degrees = []
        tier1_count = 0
        for asn in set(path):
            meta = self.as_metadata_cache.get(asn)
            if meta is not None:
                deg = (meta['degree_provider'] + meta['degree_peer']
                       + meta['degree_customer'])
                as_degrees.append(deg)
                if meta['rank'] < 100:
                    tier1_count += 1
        result = {
            'path_length': path_length,
            'unique_as_count': unique_as_count,
            'relationship_types': relationships,
            'path_entropy': path_entropy,
            'avg_degree': np.mean(as_degrees) if as_degrees else 0,
            'max_degree': np.max(as_degrees) if as_degrees else 0,
            'tier1_count': tier1_count,
        }
        self._parse_path_cache[path_tuple] = result
        return result

    # -------------------------------------------------------------------------
    # Per-community feature extraction
    # -------------------------------------------------------------------------
    def extract_community_features(self, community: str, row: pd.Series) -> Dict[str, Any]:
        """
        Extract all features for a single community according to enabled groups.

        Guarantees:
          - off_path_triples columns are NEVER emitted (removed logic).
          - category_1/2/3 are NEVER emitted (they are the label source).
        """
        features = {}
        community_asn = int(community.split(':')[0])

        # Basic counts
        if 'basic' in self.feature_groups:
            features['on_path_count'] = row['on_path_count_sum']
            features['off_path_count'] = row['off_path_count_sum']
            features['total_paths'] = (features['on_path_count']
                                       + features['off_path_count'])
            features['on_path_ratio'] = (features['on_path_count']
                                         / (features['total_paths'] + 1e-8))

        # Path lengths
        if 'path_len' in self.feature_groups:
            on_lens = [len(p) for p in row['on_path_list']]
            off_lens = [len(p) for p in row['off_path_list']]
            features['avg_on_path_length'] = np.mean(on_lens) if on_lens else 0
            features['std_on_path_length'] = np.std(on_lens) if len(on_lens) > 1 else 0
            features['avg_off_path_length'] = np.mean(off_lens) if off_lens else 0
            features['std_off_path_length'] = np.std(off_lens) if len(off_lens) > 1 else 0

        # Diversity
        if 'diversity' in self.feature_groups:
            all_on = [asn for p in row['on_path_list'] for asn in p]
            all_off = [asn for p in row['off_path_list'] for asn in p]
            features['unique_as_on_path'] = len(set(all_on))
            features['unique_as_off_path'] = len(set(all_off))
            inter = len(set(all_on) & set(all_off))
            union = len(set(all_on) | set(all_off))
            features['as_overlap'] = inter / (union + 1e-8)

        # Position
        if 'position' in self.feature_groups:
            positions = []
            for path in row['on_path_list']:
                if community_asn in path:
                    positions.append(path.index(community_asn) / len(path))
            features['avg_position_on_path'] = np.mean(positions) if positions else 0
            features['std_position_on_path'] = (np.std(positions)
                                                if len(positions) > 1 else 0)

        # Relationship ratios
        if 'relationship_ratios' in self.feature_groups:
            on_rels = []
            off_rels = []
            for path in row['on_path_list']:
                pf = self._parse_path_optimized(tuple(path))
                on_rels.extend(pf['relationship_types'])
            for path in row['off_path_list']:
                pf = self._parse_path_optimized(tuple(path))
                off_rels.extend(pf['relationship_types'])

            def count_ratios(rels):
                n = len(rels)
                peer = rels.count('peer')
                c2p = rels.count('c2p')
                p2c = rels.count('p2c')
                return peer / (n + 1e-8), c2p / (n + 1e-8), p2c / (n + 1e-8)

            on_peer, on_prov, on_cust = count_ratios(on_rels)
            off_peer, off_prov, off_cust = count_ratios(off_rels)
            features.update({
                'on_path_peer_ratio': on_peer, 'on_path_provider_ratio': on_prov,
                'on_path_customer_ratio': on_cust, 'off_path_peer_ratio': off_peer,
                'off_path_provider_ratio': off_prov, 'off_path_customer_ratio': off_cust})

        # On-path triple features
        if 'on_path_triples' in self.feature_groups:
            on_triple = self._analyze_on_path_enhanced(community_asn,
                                                       row['on_path_list'])
            features.update(self._extract_on_path_features(on_triple))

        # AS metadata (numerical, non-label)
        if 'as_metadata' in self.feature_groups:
            meta = self.as_metadata_cache.get(community_asn, {})
            features['as_rank'] = meta.get('rank', 10000)
            features['degree_provider'] = meta.get('degree_provider', 0)
            features['degree_peer'] = meta.get('degree_peer', 0)
            features['degree_customer'] = meta.get('degree_customer', 0)
            features['total_degree'] = (features['degree_provider']
                                        + features['degree_peer']
                                        + features['degree_customer'])
            features['number_prefixes'] = meta.get('number_prefixes', 0)
            features['number_addresses'] = meta.get('number_addresses', 0)

        # category_1/2/3 are label columns and are never emitted as features.
        return features

    # -------------------------------------------------------------------------
    # Categorical encoding (country_code only)
    # -------------------------------------------------------------------------
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical features. Only country_code is supported."""
        categorical_cols = ['country_code']
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.category_encoders[col] = LabelEncoder()
                    df[col] = self.category_encoders[col].fit_transform(
                        df[col].astype(str))
                else:
                    df[col] = self.category_encoders[col].transform(
                        df[col].astype(str))
        return df

    def _normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        if self.normalization_method == 'none':
            return df
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if fit:
            if self.normalization_method == 'standard':
                self.normalizer = StandardScaler()
            elif self.normalization_method == 'robust':
                self.normalizer = RobustScaler()
            elif self.normalization_method == 'minmax':
                self.normalizer = MinMaxScaler()
            elif self.normalization_method == 'quantile':
                self.normalizer = QuantileTransformer(
                    output_distribution='uniform', random_state=42)
            else:
                raise ValueError(f"Unknown normalization: {self.normalization_method}")
            df[num_cols] = self.normalizer.fit_transform(df[num_cols])
        else:
            if self.normalizer is not None:
                df[num_cols] = self.normalizer.transform(df[num_cols])
        return df

    # -------------------------------------------------------------------------
    # Labels (only place category_1/2 are read)
    # -------------------------------------------------------------------------
    def extract_labels(self, features_df: pd.DataFrame,
                       label_type: str = 'binary') -> np.ndarray:
        """
        Extract labels from metadata.
        binary     -> 1 if category_1 == 'action' else 0
        multiclass -> category_2 (integer-encoded)
        """
        labels = []
        for idx, row in features_df.iterrows():
            community = row['community']
            meta = self.community_metadata[
                self.community_metadata['community'] == community]
            if meta.empty:
                labels.append(0 if label_type == 'binary' else 'unknown')
            else:
                if label_type == 'binary':
                    lbl = 1 if meta.iloc[0]['category_1'] == 'action' else 0
                else:
                    lbl = meta.iloc[0]['category_2']
                labels.append(lbl)
        if label_type == 'multiclass':
            le = LabelEncoder()
            labels = le.fit_transform(labels)
            self.multiclass_encoder = le
        return np.array(labels)

    # -------------------------------------------------------------------------
    # Full extraction
    # -------------------------------------------------------------------------
    def extract_all_features(self, label_type: str = 'binary'
                             ) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """
        Extract features for all communities.

        Returns:
            features_norm:   DataFrame with normalized features.
            features_unnorm: DataFrame with unnormalized features.
            labels:          numpy array of labels.
        """
        all_features = []
        from tqdm import tqdm
        for idx, row in tqdm(self.community_data.iterrows(),
                             total=len(self.community_data),
                             desc="Extracting features"):
            comm = row['community']
            feats = self.extract_community_features(comm, row)
            feats['community'] = comm
            all_features.append(feats)

        df_unnorm = pd.DataFrame(all_features)
        labels = self.extract_labels(df_unnorm, label_type)
        df_unnorm = df_unnorm.drop(columns=['community'])

        # Safety net: drop any label-source columns that may have slipped in.
        leak_cols = [c for c in self.LEAKAGE_COLUMNS if c in df_unnorm.columns]
        if leak_cols:
            print(f"WARNING: dropping potential label-leakage columns: {leak_cols}")
            df_unnorm = df_unnorm.drop(columns=leak_cols)

        df_unnorm = self.encode_categorical_features(df_unnorm, fit=True)
        df_norm = self._normalize_features(df_unnorm.copy(), fit=True)

        self.feature_names = df_norm.columns.tolist()
        print(f"Extracted {len(df_norm)} samples, {len(self.feature_names)} "
              f"features. Label type: {label_type}")
        return df_norm, df_unnorm, labels

    def get_feature_group_columns(self, feature_names: List[str]) -> Dict[str, List[str]]:
        """Map each feature group to its columns present in `feature_names`."""
        group_columns = {}
        for group, pattern_list in self.FEATURE_GROUPS.items():
            group_columns[group] = [col for col in feature_names
                                    if col in pattern_list]
        return group_columns