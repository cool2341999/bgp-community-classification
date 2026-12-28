"""
model_trainer.py
Train and evaluate multiple classifiers with train/validation/test split.
Supports binary and multi-class classification, feature ablation,
hyperparameter tuning, multi-seed runs, and optional external test set
evaluation. Built-in handling for imbalanced datasets via class weights.

PyTorch models and Focal Loss have been REMOVED entirely.
"""

import numpy as np
import pandas as pd
import pickle
import json
import os
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight

import warnings
warnings.filterwarnings('ignore')


# -----------------------------------------------------------------------------
# Metric helpers
# -----------------------------------------------------------------------------
def evaluate_classification(model, X, y, task_type: str, class_names: List[str],
                            prefix: str = '', per_class_group: str = 'per_class'
                            ) -> Dict[Tuple[str, str, str], float]:
    """
    Compute overall + per-class metrics.

    Returns a dict keyed by (metric_name, group, class_name) -> float.

    Overall metrics (group='overall'):
        {prefix}accuracy, {prefix}macro_f1, {prefix}weighted_f1, {prefix}roc_auc
    Per-class metrics (group=per_class_group):
        precision, recall, f1, support
    """
    y_pred = model.predict(X)
    metrics: Dict[Tuple[str, str, str], float] = {}
    metrics[(f'{prefix}accuracy', 'overall', '')] = float(accuracy_score(y, y_pred))
    metrics[(f'{prefix}macro_f1', 'overall', '')] = float(
        f1_score(y, y_pred, average='macro', zero_division=0))
    metrics[(f'{prefix}weighted_f1', 'overall', '')] = float(
        f1_score(y, y_pred, average='weighted', zero_division=0))

    if task_type == 'binary' and hasattr(model, 'predict_proba'):
        try:
            y_proba = model.predict_proba(X)[:, 1]
            metrics[(f'{prefix}roc_auc', 'overall', '')] = float(
                roc_auc_score(y, y_proba))
        except Exception:
            pass

    n = len(class_names)
    p, r, f, s = precision_recall_fscore_support(
        y, y_pred, labels=list(range(n)), zero_division=0)
    for i, cls in enumerate(class_names):
        metrics[('precision', per_class_group, str(cls))] = float(p[i])
        metrics[('recall', per_class_group, str(cls))] = float(r[i])
        metrics[('f1', per_class_group, str(cls))] = float(f[i])
        metrics[('support', per_class_group, str(cls))] = float(s[i])
    return metrics


def aggregate_metric_records(records: List[Dict[str, Any]], output_csv: str):
    """
    Aggregate per-seed records into mean/std across seeds.

    Output CSV columns: metric, group, class, mean, std
    """
    if not records:
        print("  No records to aggregate.")
        return None

    df = pd.DataFrame(records)
    agg = (df.groupby(['metric', 'group', 'class'])['value']
             .agg(['mean', 'std']).reset_index())
    agg['std'] = agg['std'].fillna(0.0)

    metric_order = ['accuracy', 'macro_f1', 'weighted_f1', 'roc_auc', 'best_val_f1',
                    'ext_accuracy', 'ext_macro_f1', 'ext_weighted_f1', 'ext_roc_auc',
                    'precision', 'recall', 'f1', 'support']
    group_order = ['overall', 'per_class', 'ext_per_class']
    agg['_m'] = agg['metric'].apply(
        lambda m: metric_order.index(m) if m in metric_order else 999)
    agg['_g'] = agg['group'].apply(
        lambda g: group_order.index(g) if g in group_order else 999)
    agg = agg.sort_values(['_m', '_g', 'class']).drop(columns=['_m', '_g'])
    agg = agg[['metric', 'group', 'class', 'mean', 'std']]
    agg.to_csv(output_csv, index=False)
    print(f"  Aggregated metrics saved to {output_csv}")
    return agg


# -----------------------------------------------------------------------------
# Trainer
# -----------------------------------------------------------------------------
class BGPModelTrainer:
    def __init__(self, output_dir: str = './trained_models', task_type: str = 'binary',
                 class_weight_method: str = 'balanced', seed: int = 42):
        """
        Args:
            output_dir: Directory to save models.
            task_type: 'binary' or 'multiclass'.
            class_weight_method: 'balanced' (default), 'inverse_frequency', or 'none'.
            seed: Random seed for this run.
        """
        self.output_dir = output_dir
        self.task_type = task_type
        self.class_weight_method = class_weight_method
        self.seed = seed
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
        self.metric_records: List[Dict[str, Any]] = []
        self.label_encoder: Optional[LabelEncoder] = None
        self.class_names: Optional[List[str]] = None

    def _get_class_weights(self, y: np.ndarray) -> Optional[np.ndarray]:
        """Compute class weights based on the selected method."""
        if self.class_weight_method == 'none':
            return None
        classes = np.unique(y)
        if self.class_weight_method == 'balanced':
            return compute_class_weight('balanced', classes=classes, y=y)
        elif self.class_weight_method == 'inverse_frequency':
            freq = np.bincount(y) / len(y)
            weights = 1.0 / (freq + 1e-8)
            weights = weights / weights.sum() * len(classes)
            return weights
        else:
            raise ValueError(f"Unknown class_weight_method: {self.class_weight_method}")

    def create_models(self, input_dim: int, y_train: np.ndarray) -> Dict[str, Any]:
        """Create models with appropriate class weighting."""
        common = {'random_state': self.seed}

        models = {}

        if self.task_type == 'binary':
            lr_params = {'max_iter': 1000,
                         'class_weight': 'balanced' if self.class_weight_method != 'none' else None}
        else:
            lr_params = {'max_iter': 1000,
                         'class_weight': 'balanced' if self.class_weight_method != 'none' else None,
                         'multi_class': 'ovr'}
        models['logistic_regression'] = LogisticRegression(**lr_params, **common)

        models['random_forest'] = RandomForestClassifier(
            n_estimators=100, max_depth=10,
            class_weight='balanced' if self.class_weight_method != 'none' else None,
            **common)

        models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1, **common)

        if self.task_type == 'binary':
            xgb_params = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1,
                          'use_label_encoder': False, 'eval_metric': 'logloss', **common}
        else:
            xgb_params = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1,
                          'use_label_encoder': False, 'eval_metric': 'mlogloss', **common}
        models['xgboost'] = XGBClassifier(**xgb_params)

        models['mlp_sklearn'] = MLPClassifier(
            hidden_layer_sizes=(64, 32, 16), max_iter=500,
            early_stopping=True, **common)

        return models

    def _get_metrics(self, y_true, y_pred, y_proba=None):
        """Old-style metric computation (kept for backward compatibility)."""
        metrics = {'accuracy': accuracy_score(y_true, y_pred)}
        if self.task_type == 'binary':
            metrics.update({
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            })
            if y_proba is not None:
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
                except Exception:
                    metrics['roc_auc'] = 0.0
        else:
            metrics.update({
                'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
                'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            })
        return metrics

    def train_and_evaluate(self, features: np.ndarray, labels: np.ndarray,
                           train_val_test_split: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                           models_to_train: Optional[List[str]] = None,
                           use_validation_early_stopping: bool = True,
                           X_ext: Optional[np.ndarray] = None,
                           y_ext: Optional[np.ndarray] = None
                           ) -> Dict[str, Any]:
        """
        Split data into train/val/test, train models, evaluate on test set.
        If X_ext / y_ext are provided, also evaluate on the external test set.
        Per-seed metric records are appended to self.metric_records.
        """
        # Encode labels (canonical class ordering)
        self.label_encoder = LabelEncoder()
        labels_enc = self.label_encoder.fit_transform(labels)
        self.class_names = [str(c) for c in self.label_encoder.classes_]

        # Split with self.seed
        tv_ratio = train_val_test_split[0] + train_val_test_split[1]
        test_ratio = train_val_test_split[2]
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            features, labels_enc, test_size=test_ratio,
            random_state=self.seed, stratify=labels_enc)
        val_ratio_adjusted = train_val_test_split[1] / tv_ratio
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio_adjusted,
            random_state=self.seed, stratify=y_train_val)

        print(f"Data split (seed={self.seed}): "
              f"Train {len(X_train)}, Validation {len(X_val)}, Test {len(X_test)}")

        # Encode external labels with the same encoder
        y_ext_enc = None
        if X_ext is not None and y_ext is not None:
            y_ext_enc = self.label_encoder.transform(y_ext)

        # Sample weights
        class_weights = self._get_class_weights(y_train)
        if class_weights is not None:
            sample_weights = np.array([class_weights[int(y)] for y in y_train])
        else:
            sample_weights = None

        all_models = self.create_models(input_dim=features.shape[1], y_train=y_train)
        if models_to_train:
            all_models = {k: v for k, v in all_models.items() if k in models_to_train}

        results = {}
        for name, model in all_models.items():
            print(f"\n{'=' * 50}\nTraining {name}\n{'=' * 50}")

            if name == 'xgboost':
                model.fit(X_train, y_train, sample_weight=sample_weights)
            elif name == 'gradient_boosting':
                model.fit(X_train, y_train, sample_weight=sample_weights)
            elif name == 'mlp_sklearn':
                model.fit(X_train, y_train)
            else:
                model.fit(X_train, y_train)

            # Training-set metrics, stored in the result files by save_results().
            y_train_pred = model.predict(X_train)
            train_metrics = self._get_metrics(y_train, y_train_pred, None)

            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
            if y_proba is not None and self.task_type == 'binary':
                y_proba = y_proba[:, 1]
            test_metrics_old = self._get_metrics(y_test, y_pred, y_proba)

            y_val_pred = model.predict(X_val)
            val_metrics = self._get_metrics(y_val, y_val_pred)

            results[name] = {
                'model': model,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics_old,
                'y_pred': y_pred,
                'y_true': y_test,
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'classification_report': classification_report(y_test, y_pred, zero_division=0),
            }

            # New-format records for aggregation
            test_metrics_new = evaluate_classification(
                model, X_test, y_test, self.task_type, self.class_names)
            for (m, g, c), v in test_metrics_new.items():
                self.metric_records.append({
                    'seed': self.seed, 'model': name,
                    'metric': m, 'group': g, 'class': c, 'value': v})

            # best_val_f1
            if self.task_type == 'binary':
                val_f1 = float(f1_score(y_val, y_val_pred, zero_division=0))
            else:
                val_f1 = float(f1_score(y_val, y_val_pred, average='weighted', zero_division=0))
            self.metric_records.append({
                'seed': self.seed, 'model': name,
                'metric': 'best_val_f1', 'group': 'overall', 'class': '',
                'value': val_f1})

            # External test metrics
            if X_ext is not None and y_ext_enc is not None:
                ext_metrics = evaluate_classification(
                    model, X_ext, y_ext_enc, self.task_type, self.class_names,
                    prefix='ext_', per_class_group='ext_per_class')
                for (m, g, c), v in ext_metrics.items():
                    self.metric_records.append({
                        'seed': self.seed, 'model': name,
                        'metric': m, 'group': g, 'class': c, 'value': v})
                print(f"    {name}: test_macro_f1="
                      f"{test_metrics_new[('macro_f1','overall','')]:.4f}, "
                      f"best_val_f1={val_f1:.4f}, "
                      f"ext_macro_f1="
                      f"{ext_metrics[('ext_macro_f1','overall','')]:.4f}")
            else:
                print(f"    {name}: test_macro_f1="
                      f"{test_metrics_new[('macro_f1','overall','')]:.4f}, "
                      f"best_val_f1={val_f1:.4f}")

        self.results = results

        # Save per-seed test data for later test_analyzer use
        test_data = {
            'X_test': X_test, 'y_test': y_test,
            'class_names': self.class_names,
        }
        if X_ext is not None and y_ext_enc is not None:
            test_data['X_ext'] = X_ext
            test_data['y_ext'] = y_ext_enc
        with open(os.path.join(self.output_dir, 'test_data.pkl'), 'wb') as f:
            pickle.dump(test_data, f)

        # Save per-model best_val_f1
        best_val_f1_per_model = {}
        for rec in self.metric_records:
            if rec['metric'] == 'best_val_f1':
                best_val_f1_per_model[rec['model']] = rec['value']
        with open(os.path.join(self.output_dir, 'best_val_f1.json'), 'w') as f:
            json.dump(best_val_f1_per_model, f, indent=2)

        return results

    def save_results(self, feature_names: List[str] = None):
        """Save metrics, models, and reports."""
        rows = []
        for name, res in self.results.items():
            row = {'model': name}
            row.update(res['test_metrics'])
            row['train_f1'] = res['train_metrics'][
                'f1' if self.task_type == 'binary' else 'f1_macro']
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.output_dir, 'test_metrics.csv'), index=False)

        for name, res in self.results.items():
            with open(os.path.join(self.output_dir, f"{name}.pkl"), 'wb') as f:
                pickle.dump(res['model'], f)
            pd.DataFrame(res['confusion_matrix']).to_csv(
                os.path.join(self.output_dir, f"{name}_confusion.csv"), index=False)
            with open(os.path.join(self.output_dir, f"{name}_report.txt"), 'w') as f:
                f.write(res['classification_report'])

        best_metric = 'f1' if self.task_type == 'binary' else 'f1_weighted'
        best_name = max(self.results.items(),
                        key=lambda x: x[1]['test_metrics'].get(best_metric, 0))[0]
        best_info = {
            'best_model': best_name,
            'task_type': self.task_type,
            'class_weight_method': self.class_weight_method,
            'seed': self.seed,
            f'best_{best_metric}': float(self.results[best_name]['test_metrics'][best_metric]),
            'timestamp': datetime.now().isoformat()
        }
        with open(os.path.join(self.output_dir, 'best_model_info.json'), 'w') as f:
            json.dump(best_info, f, indent=2)
        print(f"\nBest model (seed={self.seed}): {best_name} "
              f"({best_metric}={best_info[f'best_{best_metric}']:.4f})")

    def compare_models(self) -> pd.DataFrame:
        """Side-by-side comparison of models."""
        if not self.results:
            print("No results to compare.")
            return pd.DataFrame()
        rows = []
        for name, res in self.results.items():
            row = {'Model': name}
            row['Train F1'] = res['train_metrics'][
                'f1' if self.task_type == 'binary' else 'f1_macro']
            row['Test F1'] = res['test_metrics'][
                'f1' if self.task_type == 'binary' else 'f1_weighted']
            if self.task_type == 'binary':
                row['Test ROC AUC'] = res['test_metrics'].get('roc_auc', 0)
            else:
                row['Test F1 Macro'] = res['test_metrics']['f1_macro']
                row['Test F1 Weighted'] = res['test_metrics']['f1_weighted']
            rows.append(row)
        df = pd.DataFrame(rows).sort_values(by='Test F1', ascending=False)
        print("\n" + "=" * 80)
        print(f"MODEL COMPARISON (seed={self.seed})")
        print(df.to_string(index=False))
        return df