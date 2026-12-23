"""
Churn prediction model training, evaluation, and comparison module.
Implements multiple algorithms with cross-validation and hyperparameter tuning.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional, Union
import joblib
import logging
import warnings

from sklearn.model_selection import (
    cross_val_score, StratifiedKFold, GridSearchCV, RandomizedSearchCV,
    train_test_split
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    brier_score_loss, make_scorer
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.pipeline import Pipeline

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("XGBoost not available. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    logging.warning("LightGBM not available. Install with: pip install lightgbm")

from config import (
    MODEL_CONFIG, CALIBRATION_CONFIG, DATA_CONFIG, MODELS_DIR, REPORTS_DIR
)
from src.preprocessing import PreprocessingPipeline, prepare_data_for_modeling

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class ChurnModelTrainer:
    """
    Comprehensive churn model training with multiple algorithms,
    hyperparameter tuning, and model comparison.
    """
    
    def __init__(self, config: MODEL_CONFIG = MODEL_CONFIG):
        self.config = config
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.cv_results = {}
        self.evaluation_results = {}
        self.preprocessor = None
        self.feature_names = None
    
    def get_base_models(self) -> Dict[str, Any]:
        """Get base model instances with default parameters."""
        models = {
            "logistic_regression": LogisticRegression(
                random_state=self.config.random_state,
                max_iter=1000,
                class_weight='balanced' if self.config.use_class_weights else None,
                n_jobs=self.config.n_jobs
            ),
            "random_forest": RandomForestClassifier(
                random_state=self.config.random_state,
                class_weight='balanced' if self.config.use_class_weights else None,
                n_jobs=self.config.n_jobs
            ),
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                random_state=self.config.random_state,
                class_weight='balanced' if self.config.use_class_weights else None
            )
        }
        
        if XGBOOST_AVAILABLE:
            models["xgboost"] = xgb.XGBClassifier(
                random_state=self.config.random_state,
                scale_pos_weight=1,  # Will be adjusted based on class balance
                n_jobs=self.config.n_jobs,
                verbosity=0,
                eval_metric='auc'
            )
        
        if LIGHTGBM_AVAILABLE:
            models["lightgbm"] = lgb.LGBMClassifier(
                random_state=self.config.random_state,
                class_weight='balanced' if self.config.use_class_weights else None,
                n_jobs=self.config.n_jobs,
                verbosity=-1
            )
        
        # Filter to only requested models
        return {k: v for k, v in models.items() if k in self.config.models}
    
    def get_param_grids(self) -> Dict[str, Dict]:
        """Get hyperparameter grids for each model."""
        grids = {
            "logistic_regression": {
                "C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "penalty": ["l2"],
                "solver": ["lbfgs", "saga"],
                "max_iter": [1000, 2000]
            },
            "random_forest": {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [5, 10, 15, 20, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", None]
            },
            "hist_gradient_boosting": {
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "max_iter": [100, 200, 300],
                "max_depth": [3, 5, 7, None],
                "min_samples_leaf": [10, 20, 30],
                "l2_regularization": [0.0, 0.1, 1.0]
            }
        }
        
        if XGBOOST_AVAILABLE:
            grids["xgboost"] = {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [3, 5, 7, 9],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
                "reg_alpha": [0, 0.1, 1],
                "reg_lambda": [1, 1.5, 2]
            }
        
        if LIGHTGBM_AVAILABLE:
            grids["lightgbm"] = {
                "n_estimators": [100, 200, 300, 500],
                "max_depth": [3, 5, 7, -1],
                "learning_rate": [0.01, 0.05, 0.1, 0.2],
                "num_leaves": [31, 63, 127],
                "subsample": [0.8, 0.9, 1.0],
                "colsample_bytree": [0.8, 0.9, 1.0],
                "reg_alpha": [0, 0.1, 1],
                "reg_lambda": [0, 0.1, 1]
            }
        
        return {k: v for k, v in grids.items() if k in self.config.models}
    
    def train_with_cv(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        model_name: str,
        model: Any,
        param_grid: Dict,
        use_random_search: bool = True
    ) -> Tuple[Any, Dict]:
        """
        Train model with cross-validation and hyperparameter tuning.
        
        Returns:
            Tuple of (best_estimator, cv_results)
        """
        logger.info(f"Training {model_name} with {'RandomizedSearch' if use_random_search else 'GridSearch'}CV...")
        
        cv = StratifiedKFold(
            n_splits=self.config.cv_folds,
            shuffle=True,
            random_state=self.config.random_state
        )
        
        # Scoring: prioritize ROC-AUC but also track others
        scoring = {
            'roc_auc': 'roc_auc',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'avg_precision': 'average_precision'
        }
        
        if use_random_search:
            search = RandomizedSearchCV(
                model, param_grid,
                n_iter=self.config.n_iter_random_search,
                cv=cv,
                scoring=scoring,
                refit='roc_auc',
                n_jobs=self.config.n_jobs,
                random_state=self.config.random_state,
                verbose=1,
                return_train_score=True
            )
        else:
            search = GridSearchCV(
                model, param_grid,
                cv=cv,
                scoring=scoring,
                refit='roc_auc',
                n_jobs=self.config.n_jobs,
                verbose=1,
                return_train_score=True
            )
        
        search.fit(X_train, y_train)
        
        cv_results = {
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_index': search.best_index_,
            'cv_results': search.cv_results_
        }
        
        logger.info(f"{model_name} best ROC-AUC: {search.best_score_:.4f}")
        logger.info(f"{model_name} best params: {search.best_params_}")
        
        return search.best_estimator_, cv_results
    
    def evaluate_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: pd.Series,
        model_name: str,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Comprehensive model evaluation.
        
        Returns:
            Dictionary with all evaluation metrics.
        """
        # Get predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= threshold).astype(int)
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'threshold': threshold,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'avg_precision': average_precision_score(y_test, y_pred_proba),
            'brier_score': brier_score_loss(y_test, y_pred_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        # ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
        metrics['roc_curve'] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': roc_thresholds.tolist()
        }
        
        # Precision-Recall curve data
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
        metrics['pr_curve'] = {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': pr_thresholds.tolist()
        }
        
        # Calibration curve data
        prob_true, prob_pred = calibration_curve(y_test, y_pred_proba, n_bins=10)
        metrics['calibration_curve'] = {
            'prob_true': prob_true.tolist(),
            'prob_pred': prob_pred.tolist()
        }
        
        return metrics
    
    def find_optimal_threshold(
        self,
        y_test: pd.Series,
        y_pred_proba: np.ndarray,
        cost_fp: float = 1.0,  # Cost of false positive (unnecessary retention)
        cost_fn: float = 5.0   # Cost of false negative (lost customer)
    ) -> Dict[str, Any]:
        """
        Find optimal threshold based on business costs.
        
        Args:
            y_test: True labels.
            y_pred_proba: Predicted probabilities.
            cost_fp: Cost of false positive.
            cost_fn: Cost of false negative.
            
        Returns:
            Dictionary with optimal threshold and metrics at that threshold.
        """
        thresholds = np.linspace(0.01, 0.99, 99)
        results = []
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
            
            # Business cost
            total_cost = fp * cost_fp + fn * cost_fn
            
            # Metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            results.append({
                'threshold': thresh,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'total_cost': total_cost,
                'fp': fp, 'fn': fn, 'tp': tp, 'tn': tn
            })
        
        results_df = pd.DataFrame(results)
        
        # Optimal by minimum cost
        min_cost_idx = results_df['total_cost'].idxmin()
        optimal_cost = results_df.loc[min_cost_idx]
        
        # Optimal by F1
        max_f1_idx = results_df['f1'].idxmax()
        optimal_f1 = results_df.loc[max_f1_idx]
        
        # Optimal by Youden's J (sensitivity + specificity - 1)
        results_df['specificity'] = results_df['tn'] / (results_df['tn'] + results_df['fp'])
        results_df['youden_j'] = results_df['recall'] + results_df['specificity'] - 1
        max_youden_idx = results_df['youden_j'].idxmax()
        optimal_youden = results_df.loc[max_youden_idx]
        
        return {
            'thresholds': results,
            'optimal_by_cost': optimal_cost.to_dict(),
            'optimal_by_f1': optimal_f1.to_dict(),
            'optimal_by_youden': optimal_youden.to_dict(),
            'cost_fp': cost_fp,
            'cost_fn': cost_fn
        }
    
    def calibrate_model(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: pd.Series,
        method: str = CALIBRATION_CONFIG.method,
        cv: int = CALIBRATION_CONFIG.cv
    ) -> CalibratedClassifierCV:
        """
        Calibrate model probabilities using CalibratedClassifierCV.
        
        Returns:
            Calibrated classifier.
        """
        logger.info(f"Calibrating model using {method} method...")
        
        calibrated = CalibratedClassifierCV(
            model, method=method, cv=cv, n_jobs=self.config.n_jobs
        )
        calibrated.fit(X_train, y_train)
        
        return calibrated
    
    def compare_models(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        X_test: np.ndarray,
        y_test: pd.Series,
        use_random_search: bool = True
    ) -> Dict[str, Any]:
        """
        Train and compare all configured models.
        
        Returns:
            Dictionary with all model results and comparison.
        """
        base_models = self.get_base_models()
        param_grids = self.get_param_grids()
        
        all_results = {}
        
        for model_name, model in base_models.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"Training {model_name}")
            logger.info(f"{'='*50}")
            
            param_grid = param_grids.get(model_name, {})
            
            # Train with CV
            best_model, cv_results = self.train_with_cv(
                X_train, y_train, model_name, model, param_grid, use_random_search
            )
            
            # Evaluate on test set
            eval_results = self.evaluate_model(best_model, X_test, y_test, model_name)
            
            # Find optimal threshold
            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            threshold_results = self.find_optimal_threshold(y_test, y_pred_proba)
            eval_results['threshold_analysis'] = threshold_results
            
            # Store results
            self.models[model_name] = best_model
            self.cv_results[model_name] = cv_results
            self.evaluation_results[model_name] = eval_results
            all_results[model_name] = {
                'model': best_model,
                'cv_results': cv_results,
                'eval_results': eval_results
            }
        
        # Select best model based on ROC-AUC (primary) and Recall (secondary)
        best_roc_auc = -1
        best_recall = -1
        
        for name, results in all_results.items():
            roc_auc = results['eval_results']['roc_auc']
            recall = results['eval_results']['recall']
            
            if roc_auc > best_roc_auc or (roc_auc == best_roc_auc and recall > best_recall):
                best_roc_auc = roc_auc
                best_recall = recall
                self.best_model = results['model']
                self.best_model_name = name
        
        logger.info(f"\nBest model: {self.best_model_name} (ROC-AUC: {best_roc_auc:.4f}, Recall: {best_recall:.4f})")
        
        return all_results
    
    def train_full_pipeline(
        self,
        df: pd.DataFrame,
        save_models: bool = True
    ) -> Dict[str, Any]:
        """
        Complete training pipeline: preprocess -> train -> evaluate -> save.
        
        Args:
            df: Raw dataset.
            save_models: Whether to save trained models.
            
        Returns:
            Dictionary with all results.
        """
        logger.info("Starting full training pipeline...")
        
        # Prepare data (includes preprocessing and split)
        prep_results = prepare_data_for_modeling(
            df, 
            save_preprocessor_path=MODELS_DIR / "preprocessor.joblib"
        )
        
        self.preprocessor = prep_results['preprocessor']
        self.feature_names = prep_results['feature_names']
        
        X_train = prep_results['X_train']
        X_test = prep_results['X_test']
        y_train = prep_results['y_train']
        y_test = prep_results['y_test']
        
        # Compare models
        all_results = self.compare_models(X_train, y_train, X_test, y_test)
        
        # Calibrate best model
        logger.info(f"\nCalibrating best model ({self.best_model_name})...")
        calibrated_model = self.calibrate_model(
            self.best_model, X_train, y_train
        )
        
        # Evaluate calibrated model
        calibrated_eval = self.evaluate_model(
            calibrated_model, X_test, y_test, 
            f"{self.best_model_name}_calibrated"
        )
        calibrated_eval['threshold_analysis'] = self.find_optimal_threshold(
            y_test, calibrated_model.predict_proba(X_test)[:, 1]
        )
        
        all_results[f"{self.best_model_name}_calibrated"] = {
            'model': calibrated_model,
            'eval_results': calibrated_eval
        }
        
        # Save models
        if save_models:
            self.save_models()
        
        # Generate comparison report
        self.generate_comparison_report(all_results)
        
        return {
            'all_results': all_results,
            'best_model_name': self.best_model_name,
            'best_model': self.best_model,
            'calibrated_model': calibrated_model,
            'preprocessor': self.preprocessor,
            'feature_names': self.feature_names,
            'prep_results': prep_results
        }
    
    def save_models(self) -> None:
        """Save all trained models and preprocessor."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        
        # Save best model
        if self.best_model is not None:
            joblib.dump(self.best_model, MODELS_DIR / "best_model.joblib")
            logger.info(f"Best model ({self.best_model_name}) saved")
        
        # Save all models
        for name, model in self.models.items():
            joblib.dump(model, MODELS_DIR / f"{name}.joblib")
        
        # Save preprocessor
        if self.preprocessor is not None:
            joblib.dump(self.preprocessor, MODELS_DIR / "preprocessor.joblib")
        
        # Save feature names
        if self.feature_names is not None:
            joblib.dump(self.feature_names, MODELS_DIR / "feature_names.joblib")
        
        logger.info(f"All models saved to {MODELS_DIR}")
    
    @classmethod
    def load_models(cls, model_dir: Path = MODELS_DIR) -> 'ChurnModelTrainer':
        """Load trained models from disk."""
        trainer = cls()
        
        # Load preprocessor
        preprocessor_path = model_dir / "preprocessor.joblib"
        if preprocessor_path.exists():
            trainer.preprocessor = joblib.load(preprocessor_path)
        
        # Load feature names
        feature_names_path = model_dir / "feature_names.joblib"
        if feature_names_path.exists():
            trainer.feature_names = joblib.load(feature_names_path)
        
        # Load best model
        best_model_path = model_dir / "best_model.joblib"
        if best_model_path.exists():
            trainer.best_model = joblib.load(best_model_path)
            # Try to determine model name
            for name in MODEL_CONFIG.models:
                model_path = model_dir / f"{name}.joblib"
                if model_path.exists():
                    loaded = joblib.load(model_path)
                    if type(loaded) == type(trainer.best_model):
                        trainer.best_model_name = name
                        break
        
        # Load all models
        for name in MODEL_CONFIG.models:
            model_path = model_dir / f"{name}.joblib"
            if model_path.exists():
                trainer.models[name] = joblib.load(model_path)
        
        logger.info(f"Models loaded from {model_dir}")
        return trainer
    
    def generate_comparison_report(self, all_results: Dict) -> Path:
        """Generate model comparison report as Markdown."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORTS_DIR / "model_comparison_report.md"
        
        with open(report_path, 'w') as f:
            f.write("# Model Comparison Report\n\n")
            f.write(f"**Best Model:** {self.best_model_name}\n\n")
            
            # Summary table
            f.write("## Summary Metrics\n\n")
            f.write("| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg Precision | Brier Score |\n")
            f.write("|-------|----------|-----------|--------|-----|---------|---------------|-------------|\n")
            
            for name, results in all_results.items():
                eval_r = results['eval_results']
                f.write(f"| {name} | {eval_r['accuracy']:.4f} | {eval_r['precision']:.4f} | "
                       f"{eval_r['recall']:.4f} | {eval_r['f1']:.4f} | "
                       f"{eval_r['roc_auc']:.4f} | {eval_r['avg_precision']:.4f} | "
                       f"{eval_r['brier_score']:.4f} |\n")
            
            # Detailed results for each model
            for name, results in all_results.items():
                f.write(f"\n## {name}\n\n")
                eval_r = results['eval_results']
                
                f.write("### Confusion Matrix\n")
                cm = eval_r['confusion_matrix']
                f.write(f"```\n[[{cm[0][0]} {cm[0][1]}]\n [{cm[1][0]} {cm[1][1]}]]\n```\n\n")
                
                f.write("### Classification Report\n")
                cr = eval_r['classification_report']
                f.write("| Class | Precision | Recall | F1 | Support |\n")
                f.write("|-------|-----------|--------|-----|---------|\n")
                for cls in ['0', '1']:
                    if cls in cr:
                        f.write(f"| {cls} | {cr[cls]['precision']:.4f} | {cr[cls]['recall']:.4f} | "
                               f"{cr[cls]['f1-score']:.4f} | {cr[cls]['support']} |\n")
                
                f.write(f"\n**Macro Avg:** {cr['macro avg']['precision']:.4f} / "
                       f"{cr['macro avg']['recall']:.4f} / {cr['macro avg']['f1-score']:.4f}\n")
                f.write(f"**Weighted Avg:** {cr['weighted avg']['precision']:.4f} / "
                       f"{cr['weighted avg']['recall']:.4f} / {cr['weighted avg']['f1-score']:.4f}\n")
                
                # Threshold analysis
                if 'threshold_analysis' in eval_r:
                    ta = eval_r['threshold_analysis']
                    f.write(f"\n### Optimal Thresholds\n")
                    f.write(f"- **By Cost (FP={ta['cost_fp']}, FN={ta['cost_fn']}):** "
                           f"{ta['optimal_by_cost']['threshold']:.3f} "
                           f"(Cost: {ta['optimal_by_cost']['total_cost']:.0f})\n")
                    f.write(f"- **By F1:** {ta['optimal_by_f1']['threshold']:.3f} "
                           f"(F1: {ta['optimal_by_f1']['f1']:.4f})\n")
                    f.write(f"- **By Youden's J:** {ta['optimal_by_youden']['threshold']:.3f} "
                           f"(J: {ta['optimal_by_youden']['youden_j']:.4f})\n")
        
        logger.info(f"Comparison report saved to {report_path}")
        return report_path


def train_churn_models(
    df: pd.DataFrame,
    save_models: bool = True
) -> Dict[str, Any]:
    """
    Convenience function to train all churn models.
    
    Args:
        df: Preprocessed dataset.
        save_models: Whether to save models to disk.
        
    Returns:
        Training results dictionary.
    """
    trainer = ChurnModelTrainer()
    return trainer.train_full_pipeline(df, save_models)


if __name__ == "__main__":
    from src.data_loader import DataLoader
    from src.feature_engineering import engineer_features
    
    try:
        loader = DataLoader()
        df = loader.load_data()
        df = loader.preprocess_initial()
        df = engineer_features(df)
        
        results = train_churn_models(df)
        print(f"Best model: {results['best_model_name']}")
        
    except FileNotFoundError:
        print("Data not found. Skipping test.")