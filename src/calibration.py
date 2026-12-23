"""
Probability calibration and threshold optimization module.
Implements calibration curves, Brier score, and business-oriented threshold selection.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
import logging
import warnings

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.base import BaseEstimator, ClassifierMixin

from config import CALIBRATION_CONFIG, RETENTION_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class ProbabilityCalibrator:
    """
    Advanced probability calibration with multiple methods and evaluation.
    """
    
    def __init__(self, method: str = CALIBRATION_CONFIG.method, cv: int = CALIBRATION_CONFIG.cv):
        self.method = method
        self.cv = cv
        self.calibrator = None
        self.is_fitted = False
        self.calibration_data = {}
    
    def fit(self, model: Any, X: np.ndarray, y: pd.Series) -> 'ProbabilityCalibrator':
        """
        Fit the calibrator on model predictions.
        
        Args:
            model: Base classifier with predict_proba method.
            X: Training features.
            y: Training labels.
            
        Returns:
            Self for chaining.
        """
        logger.info(f"Fitting {self.method} calibrator with {self.cv}-fold CV...")
        
        self.calibrator = CalibratedClassifierCV(
            model, method=self.method, cv=self.cv, n_jobs=-1
        )
        self.calibrator.fit(X, y)
        self.is_fitted = True
        
        # Store calibration curve data
        y_pred_proba = self.calibrator.predict_proba(X)[:, 1]
        prob_true, prob_pred = calibration_curve(y, y_pred_proba, n_bins=10)
        self.calibration_data = {
            'prob_true': prob_true,
            'prob_pred': prob_pred,
            'brier_score': brier_score_loss(y, y_pred_proba),
            'log_loss': log_loss(y, y_pred_proba)
        }
        
        logger.info(f"Calibration complete. Brier Score: {self.calibration_data['brier_score']:.4f}")
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get calibrated probabilities."""
        if not self.is_fitted:
            raise ValueError("Calibrator not fitted. Call fit() first.")
        return self.calibrator.predict_proba(X)
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Get calibrated predictions at given threshold."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= threshold).astype(int)
    
    def get_calibration_data(self) -> Dict:
        """Get calibration curve data for plotting."""
        return self.calibration_data


def compare_calibration_methods(
    model: Any, X: np.ndarray, y: pd.Series,
    methods: List[str] = ['sigmoid', 'isotonic']
) -> Dict[str, Dict]:
    """
    Compare different calibration methods.
    
    Returns:
        Dictionary with results for each method.
    """
    results = {}
    
    for method in methods:
        logger.info(f"Testing {method} calibration...")
        calibrator = ProbabilityCalibrator(method=method)
        calibrator.fit(model, X, y)
        
        y_pred_proba = calibrator.predict_proba(X)[:, 1]
        
        results[method] = {
            'calibrator': calibrator,
            'brier_score': brier_score_loss(y, y_pred_proba),
            'log_loss': log_loss(y, y_pred_proba),
            'calibration_data': calibrator.get_calibration_data()
        }
        
        logger.info(f"  {method}: Brier={results[method]['brier_score']:.4f}, LogLoss={results[method]['log_loss']:.4f}")
    
    return results


def plot_calibration_comparison(
    calibration_results: Dict[str, Dict],
    y_true: pd.Series,
    y_pred_uncalibrated: np.ndarray,
    save_path: Optional[str] = None
) -> Any:
    """Plot calibration comparison (requires plotly)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Calibration Curves", "Histogram of Predicted Probabilities")
        )
        
        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines', name='Perfect Calibration',
            line=dict(dash='dash', color='gray'),
            showlegend=True
        ), row=1, col=1)
        
        # Uncalibrated
        prob_true, prob_pred = calibration_curve(y_true, y_pred_uncalibrated, n_bins=10)
        fig.add_trace(go.Scatter(
            x=prob_pred, y=prob_true,
            mode='lines+markers', name=f'Uncalibrated (Brier={brier_score_loss(y_true, y_pred_uncalibrated):.4f})',
            marker=dict(size=8)
        ), row=1, col=1)
        
        # Calibrated methods
        colors = ['blue', 'red', 'green', 'orange']
        for idx, (method, result) in enumerate(calibration_results.items()):
            cal_data = result['calibration_data']
            fig.add_trace(go.Scatter(
                x=cal_data['prob_pred'], y=cal_data['prob_true'],
                mode='lines+markers', 
                name=f'{method.capitalize()} (Brier={result["brier_score"]:.4f})',
                marker=dict(size=8),
                line=dict(color=colors[idx % len(colors)])
            ), row=1, col=1)
        
        # Histogram of probabilities
        fig.add_trace(go.Histogram(
            x=y_pred_uncalibrated, name='Uncalibrated', opacity=0.5, nbinsx=20
        ), row=1, col=2)
        
        for idx, (method, result) in enumerate(calibration_results.items()):
            calibrator = result['calibrator']
            y_pred_cal = calibrator.predict_proba(calibrator.calibrator.cv_results_['params'][0]['model'].__dict__.get('_X', np.array([])))
            # This is complex - skip histogram for calibrated for simplicity
        
        fig.update_layout(
            title="Calibration Method Comparison",
            template="plotly_white",
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        
        return fig
    except ImportError:
        logger.warning("Plotly not available for calibration plotting")
        return None


class ThresholdOptimizer:
    """
    Business-oriented threshold optimization.
    Considers costs of false positives/negatives and outreach capacity.
    """
    
    def __init__(
        self,
        cost_fp: float = 1.0,      # Cost of false positive (wasted retention effort)
        cost_fn: float = 5.0,      # Cost of false negative (lost customer value)
        capacity: int = None,      # Monthly outreach capacity
        clv_per_customer: float = None  # Average CLV for cost scaling
    ):
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        self.capacity = capacity or RETENTION_CONFIG.monthly_outreach_capacity
        self.clv_per_customer = clv_per_customer
        self.threshold_analysis = None
    
    def analyze_thresholds(
        self,
        y_true: pd.Series,
        y_pred_proba: np.ndarray,
        customer_clv: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive threshold analysis with business metrics.
        
        Args:
            y_true: True labels.
            y_pred_proba: Predicted probabilities.
            customer_clv: Optional CLV per customer for value-weighted analysis.
            
        Returns:
            Dictionary with threshold analysis results.
        """
        thresholds = np.linspace(0.01, 0.99, 99)
        results = []
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            # Basic metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            accuracy = (tp + tn) / (tp + tn + fp + fn)
            
            # Business costs
            if customer_clv is not None:
                # Value-weighted costs
                fp_cost = np.sum(customer_clv[y_pred == 1][y_true[y_pred == 1] == 0]) * 0.1  # 10% of CLV wasted
                fn_cost = np.sum(customer_clv[y_pred == 0][y_true[y_pred == 0] == 1])  # Full CLV lost
            else:
                fp_cost = fp * self.cost_fp
                fn_cost = fn * self.cost_fn
            
            total_cost = fp_cost + fn_cost
            
            # Outreach volume
            outreach_count = tp + fp
            within_capacity = outreach_count <= self.capacity
            
            # Expected value saved
            if customer_clv is not None:
                # Value of retained customers (TP * CLV * retention_success_rate)
                retention_success = 0.3  # Assumed
                value_saved = tp * np.mean(customer_clv[y_true == 1]) * retention_success
            else:
                value_saved = tp * self.cost_fn  # Simplified
            
            net_benefit = value_saved - fp_cost
            
            results.append({
                'threshold': thresh,
                'precision': precision,
                'recall': recall,
                'specificity': specificity,
                'f1': f1,
                'accuracy': accuracy,
                'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                'outreach_count': outreach_count,
                'within_capacity': within_capacity,
                'fp_cost': fp_cost,
                'fn_cost': fn_cost,
                'total_cost': total_cost,
                'value_saved': value_saved,
                'net_benefit': net_benefit,
                'youden_j': recall + specificity - 1
            })
        
        results_df = pd.DataFrame(results)
        
        # Find optimal thresholds by different criteria
        opt_cost = results_df.loc[results_df['total_cost'].idxmin()]
        opt_f1 = results_df.loc[results_df['f1'].idxmax()]
        opt_youden = results_df.loc[results_df['youden_j'].idxmax()]
        opt_net_benefit = results_df.loc[results_df['net_benefit'].idxmax()]
        
        # Capacity-constrained optimal
        capacity_feasible = results_df[results_df['within_capacity']]
        if len(capacity_feasible) > 0:
            opt_capacity = capacity_feasible.loc[capacity_feasible['net_benefit'].idxmax()]
        else:
            opt_capacity = opt_net_benefit
        
        self.threshold_analysis = {
            'thresholds': results,
            'optimal_by_cost': opt_cost.to_dict(),
            'optimal_by_f1': opt_f1.to_dict(),
            'optimal_by_youden': opt_youden.to_dict(),
            'optimal_by_net_benefit': opt_net_benefit.to_dict(),
            'optimal_by_capacity': opt_capacity.to_dict(),
            'cost_fp': self.cost_fp,
            'cost_fn': self.cost_fn,
            'capacity': self.capacity
        }
        
        return self.threshold_analysis
    
    def get_recommended_threshold(
        self, 
        criterion: str = 'net_benefit'
    ) -> float:
        """
        Get recommended threshold based on criterion.
        
        Criteria:
        - 'cost': Minimum total cost
        - 'f1': Maximum F1 score
        - 'youden': Maximum Youden's J
        - 'net_benefit': Maximum net benefit
        - 'capacity': Maximum net benefit within capacity
        """
        if self.threshold_analysis is None:
            raise ValueError("Run analyze_thresholds() first.")
        
        criterion_map = {
            'cost': 'optimal_by_cost',
            'f1': 'optimal_by_f1',
            'youden': 'optimal_by_youden',
            'net_benefit': 'optimal_by_net_benefit',
            'capacity': 'optimal_by_capacity'
        }
        
        key = criterion_map.get(criterion, 'optimal_by_net_benefit')
        return self.threshold_analysis[key]['threshold']
    
    def plot_threshold_analysis(self, save_path: Optional[str] = None) -> Any:
        """Plot threshold analysis results."""
        if self.threshold_analysis is None:
            raise ValueError("Run analyze_thresholds() first.")
        
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            df = pd.DataFrame(self.threshold_analysis['thresholds'])
            
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    "Precision, Recall, F1 vs Threshold",
                    "Costs and Net Benefit vs Threshold",
                    "Outreach Volume vs Threshold",
                    "Confusion Matrix Components"
                )
            )
            
            # 1. Precision, Recall, F1
            for metric, color in [('precision', 'blue'), ('recall', 'red'), ('f1', 'green')]:
                fig.add_trace(go.Scatter(
                    x=df['threshold'], y=df[metric],
                    mode='lines', name=metric.capitalize(), line=dict(color=color)
                ), row=1, col=1)
            
            # Mark optimals
            for opt_name, color, symbol in [
                ('optimal_by_f1', 'green', 'star'),
                ('optimal_by_cost', 'orange', 'diamond'),
                ('optimal_by_net_benefit', 'purple', 'star')
            ]:
                opt = self.threshold_analysis[opt_name]
                fig.add_trace(go.Scatter(
                    x=[opt['threshold']], y=[opt['f1']],
                    mode='markers', name=opt_name.replace('_', ' ').title(),
                    marker=dict(size=12, color=color, symbol=symbol)
                ), row=1, col=1)
            
            # 2. Costs and Net Benefit
            fig.add_trace(go.Scatter(
                x=df['threshold'], y=df['total_cost'],
                mode='lines', name='Total Cost', line=dict(color='red', width=2)
            ), row=1, col=2)
            fig.add_trace(go.Scatter(
                x=df['threshold'], y=df['net_benefit'],
                mode='lines', name='Net Benefit', line=dict(color='green', width=2)
            ), row=1, col=2)
            
            opt_nb = self.threshold_analysis['optimal_by_net_benefit']
            fig.add_trace(go.Scatter(
                x=[opt_nb['threshold']], y=[opt_nb['net_benefit']],
                mode='markers', name='Max Net Benefit',
                marker=dict(size=12, color='purple', symbol='star')
            ), row=1, col=2)
            
            # 3. Outreach Volume
            fig.add_trace(go.Scatter(
                x=df['threshold'], y=df['outreach_count'],
                mode='lines', name='Outreach Count', line=dict(color='blue', width=2)
            ), row=2, col=1)
            fig.add_trace(go.Scatter(
                x=[df['threshold'].min(), df['threshold'].max()],
                y=[self.capacity, self.capacity],
                mode='lines', name='Capacity', line=dict(dash='dash', color='red')
            ), row=2, col=1)
            
            # 4. Confusion Matrix Components
            for metric, color in [('tp', 'green'), ('fp', 'red'), ('tn', 'blue'), ('fn', 'orange')]:
                fig.add_trace(go.Scatter(
                    x=df['threshold'], y=df[metric],
                    mode='lines', name=metric.upper(), line=dict(color=color)
                ), row=2, col=2)
            
            fig.update_layout(
                height=800,
                title="Threshold Optimization Analysis",
                template="plotly_white",
                showlegend=True
            )
            
            if save_path:
                fig.write_html(save_path)
            
            return fig
        except ImportError:
            logger.warning("Plotly not available for threshold plotting")
            return None


def calculate_brier_score_decomposition(
    y_true: pd.Series, y_pred_proba: np.ndarray
) -> Dict[str, float]:
    """
    Decompose Brier score into calibration, refinement, and uncertainty components.
    
    Brier Score = Calibration + Refinement - Uncertainty
    
    Returns:
        Dictionary with decomposition components.
    """
    # Overall Brier score
    brier = brier_score_loss(y_true, y_pred_proba)
    
    # Uncertainty (irreducible)
    p = y_true.mean()
    uncertainty = p * (1 - p)
    
    # Calibration (reliability) - using 10 bins
    prob_true, prob_pred = calibration_curve(y_true, y_pred_proba, n_bins=10)
    bin_counts = np.histogram(y_pred_proba, bins=10, range=(0, 1))[0]
    
    calibration = np.sum(bin_counts * (prob_true - prob_pred) ** 2) / len(y_true)
    
    # Refinement (resolution)
    refinement = np.sum(bin_counts * (prob_true - p) ** 2) / len(y_true)
    
    # Check decomposition
    decomposed = calibration + refinement - uncertainty
    
    return {
        'brier_score': brier,
        'calibration': calibration,
        'refinement': refinement,
        'uncertainty': uncertainty,
        'decomposed_total': decomposed,
        'decomposition_error': abs(brier - decomposed)
    }


def expected_calibration_error(
    y_true: pd.Series, y_pred_proba: np.ndarray, n_bins: int = 10
) -> float:
    """
    Calculate Expected Calibration Error (ECE).
    
    ECE = sum(|accuracy_bin - confidence_bin| * n_bin / N)
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_pred_proba > bin_lower) & (y_pred_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_pred_proba[in_bin].mean()
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece


def maximum_calibration_error(
    y_true: pd.Series, y_pred_proba: np.ndarray, n_bins: int = 10
) -> float:
    """Calculate Maximum Calibration Error (MCE)."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    mce = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_pred_proba > bin_lower) & (y_pred_proba <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = y_true[in_bin].mean()
            avg_confidence_in_bin = y_pred_proba[in_bin].mean()
            mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
    
    return mce


if __name__ == "__main__":
    print("Calibration module ready.")
    print("Use with trained models from churn_model.py")