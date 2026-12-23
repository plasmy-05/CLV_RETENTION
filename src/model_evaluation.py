"""
Model evaluation and visualization module.
Creates detailed evaluation plots and reports.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
from typing import Dict, List, Any, Optional
import joblib
import logging

from config import REPORTS_DIR, MODELS_DIR, DASHBOARD_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation with visualizations."""
    
    def __init__(self, results: Dict[str, Any]):
        self.results = results
        self.figures = {}
    
    def plot_roc_curves(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot ROC curves for all models."""
        fig = go.Figure()
        
        # Add diagonal reference line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines', name='Random Classifier',
            line=dict(dash='dash', color='gray'),
            showlegend=True
        ))
        
        for name, results in self.results.items():
            if 'eval_results' not in results:
                continue
            
            eval_r = results['eval_results']
            if 'roc_curve' not in eval_r:
                continue
            
            roc = eval_r['roc_curve']
            fig.add_trace(go.Scatter(
                x=roc['fpr'], y=roc['tpr'],
                mode='lines', name=f"{name} (AUC={eval_r['roc_auc']:.3f})",
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_white",
            width=700, height=600,
            legend=dict(x=0.6, y=0.1)
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['roc_curves'] = fig
        return fig
    
    def plot_precision_recall_curves(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot Precision-Recall curves for all models."""
        fig = go.Figure()
        
        for name, results in self.results.items():
            if 'eval_results' not in results:
                continue
            
            eval_r = results['eval_results']
            if 'pr_curve' not in eval_r:
                continue
            
            pr = eval_r['pr_curve']
            fig.add_trace(go.Scatter(
                x=pr['recall'], y=pr['precision'],
                mode='lines', name=f"{name} (AP={eval_r['avg_precision']:.3f})",
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title="Precision-Recall Curves Comparison",
            xaxis_title="Recall",
            yaxis_title="Precision",
            template="plotly_white",
            width=700, height=600,
            legend=dict(x=0.6, y=0.1)
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['pr_curves'] = fig
        return fig
    
    def plot_calibration_curves(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot calibration curves for all models."""
        fig = go.Figure()
        
        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines', name='Perfect Calibration',
            line=dict(dash='dash', color='gray')
        ))
        
        for name, results in self.results.items():
            if 'eval_results' not in results:
                continue
            
            eval_r = results['eval_results']
            if 'calibration_curve' not in eval_r:
                continue
            
            cal = eval_r['calibration_curve']
            fig.add_trace(go.Scatter(
                x=cal['prob_pred'], y=cal['prob_true'],
                mode='lines+markers', name=f"{name} (Brier={eval_r['brier_score']:.4f})",
                marker=dict(size=8)
            ))
        
        fig.update_layout(
            title="Calibration Curves (Reliability Diagrams)",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Fraction of Positives",
            template="plotly_white",
            width=700, height=600
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['calibration_curves'] = fig
        return fig
    
    def plot_confusion_matrices(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot confusion matrices for all models as heatmaps."""
        model_names = [name for name in self.results.keys() if 'eval_results' in self.results[name]]
        n_models = len(model_names)
        
        if n_models == 0:
            return go.Figure()
        
        n_cols = min(3, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=model_names,
            vertical_spacing=0.1
        )
        
        for idx, name in enumerate(model_names):
            row = idx // n_cols + 1
            col = idx % n_cols + 1
            
            eval_r = self.results[name]['eval_results']
            cm = eval_r['confusion_matrix']
            
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=['Pred: 0', 'Pred: 1'],
                    y=['True: 0', 'True: 1'],
                    colorscale='Blues',
                    showscale=False,
                    text=cm,
                    texttemplate='%{text}',
                    textfont={"size": 16}
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            height=300 * n_rows,
            title="Confusion Matrices",
            template="plotly_white"
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['confusion_matrices'] = fig
        return fig
    
    def plot_metric_comparison(self, save_path: Optional[Path] = None) -> go.Figure:
        """Plot bar chart comparing key metrics across models."""
        model_names = []
        metrics_data = {
            'Accuracy': [], 'Precision': [], 'Recall': [], 
            'F1': [], 'ROC-AUC': [], 'Avg Precision': [], 'Brier Score': []
        }
        
        for name, results in self.results.items():
            if 'eval_results' not in results:
                continue
            
            eval_r = results['eval_results']
            model_names.append(name)
            metrics_data['Accuracy'].append(eval_r['accuracy'])
            metrics_data['Precision'].append(eval_r['precision'])
            metrics_data['Recall'].append(eval_r['recall'])
            metrics_data['F1'].append(eval_r['f1'])
            metrics_data['ROC-AUC'].append(eval_r['roc_auc'])
            metrics_data['Avg Precision'].append(eval_r['avg_precision'])
            metrics_data['Brier Score'].append(eval_r['brier_score'])
        
        if not model_names:
            return go.Figure()
        
        fig = go.Figure()
        
        for metric, values in metrics_data.items():
            fig.add_trace(go.Bar(
                name=metric,
                x=model_names,
                y=values,
                text=[f"{v:.3f}" for v in values],
                textposition='auto'
            ))
        
        fig.update_layout(
            title="Model Metrics Comparison",
            xaxis_title="Model",
            yaxis_title="Score",
            template="plotly_white",
            barmode='group',
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures['metric_comparison'] = fig
        return fig
    
    def plot_threshold_analysis(
        self, 
        model_name: str, 
        save_path: Optional[Path] = None
    ) -> go.Figure:
        """Plot threshold analysis for a specific model."""
        if model_name not in self.results:
            return go.Figure()
        
        eval_r = self.results[model_name]['eval_results']
        if 'threshold_analysis' not in eval_r:
            return go.Figure()
        
        ta = eval_r['threshold_analysis']
        thresholds_df = pd.DataFrame(ta['thresholds'])
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Precision, Recall, F1 vs Threshold",
                "Total Cost vs Threshold",
                "Confusion Matrix Counts vs Threshold",
                "Youden's J vs Threshold"
            )
        )
        
        # 1. Precision, Recall, F1
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['precision'],
            mode='lines', name='Precision', line=dict(color='blue')
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['recall'],
            mode='lines', name='Recall', line=dict(color='red')
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['f1'],
            mode='lines', name='F1', line=dict(color='green')
        ), row=1, col=1)
        
        # Mark optimal thresholds
        for opt_name, color in [
            ('optimal_by_f1', 'green'), 
            ('optimal_by_cost', 'orange'), 
            ('optimal_by_youden', 'purple')
        ]:
            opt = ta[opt_name]
            fig.add_trace(go.Scatter(
                x=[opt['threshold']], y=[opt['f1']],
                mode='markers', name=opt_name.replace('_', ' ').title(),
                marker=dict(size=12, color=color, symbol='star')
            ), row=1, col=1)
        
        # 2. Total Cost
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['total_cost'],
            mode='lines', name='Total Cost', line=dict(color='red', width=3)
        ), row=1, col=2)
        
        opt_cost = ta['optimal_by_cost']
        fig.add_trace(go.Scatter(
            x=[opt_cost['threshold']], y=[opt_cost['total_cost']],
            mode='markers', name='Min Cost',
            marker=dict(size=12, color='orange', symbol='star')
        ), row=1, col=2)
        
        # 3. Confusion Matrix Counts
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['tp'],
            mode='lines', name='TP', line=dict(color='green')
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['fp'],
            mode='lines', name='FP', line=dict(color='red')
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['fn'],
            mode='lines', name='FN', line=dict(color='orange')
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['tn'],
            mode='lines', name='TN', line=dict(color='blue')
        ), row=2, col=1)
        
        # 4. Youden's J
        fig.add_trace(go.Scatter(
            x=thresholds_df['threshold'], y=thresholds_df['youden_j'],
            mode='lines', name="Youden's J", line=dict(color='purple', width=3)
        ), row=2, col=2)
        
        opt_youden = ta['optimal_by_youden']
        fig.add_trace(go.Scatter(
            x=[opt_youden['threshold']], y=[opt_youden['youden_j']],
            mode='markers', name='Max Youden J',
            marker=dict(size=12, color='purple', symbol='star')
        ), row=2, col=2)
        
        fig.update_layout(
            height=800,
            title=f"Threshold Analysis: {model_name}",
            template="plotly_white",
            showlegend=True
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures[f'threshold_analysis_{model_name}'] = fig
        return fig
    
    def plot_feature_importance(
        self, 
        model_name: str, 
        feature_names: List[str],
        top_n: int = 20,
        save_path: Optional[Path] = None
    ) -> go.Figure:
        """Plot feature importance for tree-based models."""
        if model_name not in self.results:
            return go.Figure()
        
        model = self.results[model_name]['model']
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            logger.warning(f"Model {model_name} doesn't have feature importance")
            return go.Figure()
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names[:len(importances)],
            'importance': importances
        }).sort_values('importance', ascending=True).tail(top_n)
        
        fig = go.Figure(go.Bar(
            x=importance_df['importance'],
            y=importance_df['feature'],
            orientation='h',
            marker_color=px.colors.sequential.Viridis,
            text=importance_df['importance'].round(4),
            textposition='auto'
        ))
        
        fig.update_layout(
            title=f"Top {top_n} Feature Importances: {model_name}",
            xaxis_title="Importance",
            yaxis_title="Feature",
            template="plotly_white",
            height=max(400, top_n * 25),
            yaxis=dict(autorange="reversed")
        )
        
        if save_path:
            fig.write_html(save_path)
        
        self.figures[f'feature_importance_{model_name}'] = fig
        return fig
    
    def generate_all_evaluation_plots(self, output_dir: Optional[Path] = None) -> Dict[str, go.Figure]:
        """Generate all evaluation plots."""
        if output_dir is None:
            output_dir = REPORTS_DIR / "evaluation_plots"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Generating all evaluation plots...")
        
        self.plot_roc_curves(output_dir / "roc_curves.html")
        self.plot_precision_recall_curves(output_dir / "pr_curves.html")
        self.plot_calibration_curves(output_dir / "calibration_curves.html")
        self.plot_confusion_matrices(output_dir / "confusion_matrices.html")
        self.plot_metric_comparison(output_dir / "metric_comparison.html")
        
        # Threshold analysis for best model
        if 'best_model_name' in self.results:
            best_name = self.results['best_model_name']
            self.plot_threshold_analysis(best_name, output_dir / f"threshold_analysis_{best_name}.html")
        
        logger.info(f"All evaluation plots saved to {output_dir}")
        return self.figures


def evaluate_model_predictions(
    y_true: pd.Series,
    y_pred_proba: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Comprehensive evaluation of model predictions.
    
    Returns:
        Dictionary with all evaluation metrics.
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score, confusion_matrix,
        classification_report, roc_curve, precision_recall_curve,
        calibration_curve, brier_score_loss
    )
    
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_pred_proba),
        'avg_precision': average_precision_score(y_true, y_pred_proba),
        'brier_score': brier_score_loss(y_true, y_pred_proba),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        'classification_report': classification_report(y_true, y_pred, output_dict=True)
    }
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    metrics['roc_curve'] = {
        'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'thresholds': thresholds.tolist()
    }
    
    # PR curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
    metrics['pr_curve'] = {
        'precision': precision.tolist(), 'recall': recall.tolist(), 'thresholds': pr_thresholds.tolist()
    }
    
    # Calibration
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
    metrics['calibration_curve'] = {
        'prob_true': prob_true.tolist(), 'prob_pred': prob_pred.tolist()
    }
    
    return metrics


if __name__ == "__main__":
    print("Model evaluation module ready.")
    print("Use with trained model results from churn_model.py")