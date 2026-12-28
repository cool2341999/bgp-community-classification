"""
test_analyzer.py
Load trained models per seed and evaluate them on the corresponding saved
test data (internal + optional external). Aggregate mean/std across seeds
in the format:
    metric,group,class,mean,std
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional

from model_trainer import evaluate_classification, aggregate_metric_records

import warnings
warnings.filterwarnings('ignore')


class BGPTestAnalyzer:
    """
    Load per-seed trained models and evaluate them on saved test data
    (internal + optional external), then aggregate metrics across seeds.
    """

    def __init__(self, models_dir: str = './trained_models', task_type: str = 'binary'):
        self.models_dir = models_dir
        self.task_type = task_type

    def _evaluate_one_seed(self, seed: int,
                           model_names: List[str]) -> List[Dict[str, Any]]:
        seed_dir = os.path.join(self.models_dir, f'seed_{seed}')
        if not os.path.isdir(seed_dir):
            print(f"Skipping seed {seed}: {seed_dir} not found.")
            return []

        test_data_path = os.path.join(seed_dir, 'test_data.pkl')
        if not os.path.exists(test_data_path):
            print(f"Skipping seed {seed}: test_data.pkl not found.")
            return []

        with open(test_data_path, 'rb') as f:
            test_data = pickle.load(f)
        X_test = test_data['X_test']
        y_test = test_data['y_test']
        class_names = test_data.get('class_names', ['0', '1'])
        X_ext = test_data.get('X_ext')
        y_ext = test_data.get('y_ext')

        records = []
        for model_name in model_names:
            model_path = os.path.join(seed_dir, f'{model_name}.pkl')
            if not os.path.exists(model_path):
                print(f"  Skipping {model_name} (seed {seed}): model file not found.")
                continue
            with open(model_path, 'rb') as f:
                model = pickle.load(f)

            # Internal test
            metrics = evaluate_classification(model, X_test, y_test,
                                              self.task_type, class_names)
            for (m, g, c), v in metrics.items():
                records.append({
                    'seed': seed, 'model': model_name,
                    'metric': m, 'group': g, 'class': c, 'value': v})

            # External test (if saved)
            if X_ext is not None and y_ext is not None:
                ext_metrics = evaluate_classification(
                    model, X_ext, y_ext, self.task_type, class_names,
                    prefix='ext_', per_class_group='ext_per_class')
                for (m, g, c), v in ext_metrics.items():
                    records.append({
                        'seed': seed, 'model': model_name,
                        'metric': m, 'group': g, 'class': c, 'value': v})

            print(f"  Seed {seed} | {model_name}: "
                  f"acc={metrics[('accuracy','overall','')]:.4f}, "
                  f"macro_f1={metrics[('macro_f1','overall','')]:.4f}")

        return records

    def evaluate_all_seeds(self, seeds: List[int],
                           model_names: List[str]) -> List[Dict[str, Any]]:
        """Evaluate all seeds and return flat metric records."""
        all_records = []
        for seed in seeds:
            all_records.extend(self._evaluate_one_seed(seed, model_names))
        return all_records

    def aggregate_and_save(self, records: List[Dict[str, Any]],
                           model_names: List[str], output_dir: str):
        """Save per-model aggregated CSVs to output_dir."""
        os.makedirs(output_dir, exist_ok=True)
        for model_name in model_names:
            model_records = [r for r in records if r['model'] == model_name]
            if not model_records:
                continue
            out_csv = os.path.join(output_dir, f'aggregated_metrics_{model_name}.csv')
            print(f"\nModel: {model_name}")
            df = aggregate_metric_records(model_records, out_csv)
            if df is not None:
                print(df.to_string(index=False))


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='Evaluate trained models (multi-seed aggregation)')
    parser.add_argument('--models-dir', default='./trained_models')
    parser.add_argument('--output-dir', default='./test_results')
    parser.add_argument('--models', nargs='+',
                        default=['logistic_regression', 'random_forest',
                                 'xgboost', 'mlp_sklearn'])
    parser.add_argument('--seeds', type=str, default='42')
    parser.add_argument('--task-type', choices=['binary', 'multiclass'],
                        default='binary')
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    analyzer = BGPTestAnalyzer(models_dir=args.models_dir, task_type=args.task_type)
    records = analyzer.evaluate_all_seeds(seeds, args.models)
    if records:
        analyzer.aggregate_and_save(records, args.models, args.output_dir)


if __name__ == '__main__':
    main()