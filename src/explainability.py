"""
Model Explainability module.
Provides global and local explanations using feature importance, SHAP values, and coefficients.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
import warnings

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logging.warning("SHAP not available. Install with: pip install shap")

from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator

from config import MODELS_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class ModelExplainer:
    """
    Unified interface for model explainability.
    Supports global and local explanations for different model types.
    """
    
    def __init__(self, model: BaseEstimator, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize appropriate SHAP explainer based on model type."""
        if not SHAP_AVAILABLE:
            return
        
        model_type = type(self.model).__name__
        
        try:
            if 'Linear' in model_type or 'Logistic' in model_type:
                self.explainer = shap.LinearExplainer(self.model, np.zeros((1, len(self.feature_names))))
            elif 'Tree' in model_type or 'Forest' in model_type or 'Boosting' in model_type or 'XGB' in model_type or 'LGBM' in model_type:
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Use kernel explainer as fallback (slow)
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba, 
                    np.zeros((10, len(self.feature_names)))
                )
            logger.info(f"Initialized SHAP explainer: {type(self.explainer).__name__}")
        except Exception as e:
            logger.warning(f"Could not initialize SHAP explainer: {e}")
            self.explainer = None
    
    def get_global_feature_importance(
        self, 
        X: np.ndarray, 
        method: str = 'auto',
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Get global feature importance using multiple methods.
        
        Methods:
        - 'builtin': Model's built-in feature_importances_ or coef_
        - 'permutation': Permutation importance
        - 'shap': SHAP mean absolute values
        - 'auto': Best available method
        """
        importances = {}
        
        # 1. Built-in importance
        if hasattr(self.model, 'feature_importances_'):
            importances['builtin'] = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances['builtin'] = np.abs(self.model.coef_[0])
        
        # 2. Permutation importance (model-agnostic)
        if method in ['permutation', 'auto']:
            try:
                perm_result = permutation_importance(
                    self.model, X, np.zeros(X.shape[0]),  # y not needed for importance
                    n_repeats=10, random_state=42, n_jobs=-1
                )
                importances['permutation'] = perm_result.importances_mean
            except Exception as e:
                logger.warning(f"Permutation importance failed: {e}")
        
        # 3. SHAP importance
        if method in ['shap', 'auto'] and SHAP_AVAILABLE and self.explainer:
            try:
                shap_values = self.explainer.shap_values(X)
                if isinstance(shap_values, list):
                    shap_values = shap_values[1]  # Positive class for binary
                importances['shap'] = np.mean(np.abs(shap_values), axis=0)
            except Exception as e:
                logger.warning(f"SHAP importance failed: {e}")
        
        # Combine into DataFrame
        df = pd.DataFrame({'feature': self.feature_names})
        
        for method_name, values in importances.items():
            if len(values) == len(self.feature_names):
                df[f'importance_{method_name}'] = values
        
        # Create ensemble importance (average of available methods)
        importance_cols = [c for c in df.columns if c.startswith('importance_')]
        if importance_cols:
            df['importance_ensemble'] = df[importance_cols].mean(axis=1)
            df = df.sort_values('importance_ensemble', ascending=False)
        
        return df.head(top_n)
    
    def get_local_explanation(
        self, 
        X: np.ndarray, 
        index: int = 0,
        top_n: int = 10
    ) -> pd.DataFrame:
        """
        Get local explanation for a single prediction.
        
        Returns DataFrame with feature contributions.
        """
        if not SHAP_AVAILABLE or self.explainer is None:
            return self._fallback_local_explanation(X, index, top_n)
        
        try:
            # Get SHAP values for single instance
            instance = X[index:index+1]
            shap_values = self.explainer.shap_values(instance)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Positive class
            
            # Base value (expected model output)
            if hasattr(self.explainer, 'expected_value'):
                base_value = self.explainer.expected_value
                if isinstance(base_value, (list, np.ndarray)):
                    base_value = base_value[1] if len(base_value) > 1 else base_value[0]
            else:
                base_value = 0
            
            # Create explanation DataFrame
            contributions = shap_values[0]
            exp_df = pd.DataFrame({
                'feature': self.feature_names,
                'value': instance[0],
                'shap_contribution': contributions
            })
            
            exp_df['abs_contribution'] = np.abs(exp_df['shap_contribution'])
            exp_df = exp_df.sort_values('abs_contribution', ascending=False).head(top_n)
            exp_df['direction'] = np.where(exp_df['shap_contribution'] > 0, 'Increases Churn Risk', 'Decreases Churn Risk')
            
            return exp_df
        
        except Exception as e:
            logger.warning(f"SHAP local explanation failed: {e}")
            return self._fallback_local_explanation(X, index, top_n)
    
    def _fallback_local_explanation(
        self, 
        X: np.ndarray, 
        index: int, 
        top_n: int
    ) -> pd.DataFrame:
        """Fallback local explanation using coefficients or feature importance."""
        instance = X[index]
        
        if hasattr(self.model, 'coef_'):
            # Linear model: contribution = coefficient * feature_value
            coef = self.model.coef_[0]
            contributions = coef * instance
        elif hasattr(self.model, 'feature_importances_'):
            # Tree model: approximate with feature importance * normalized value
            importances = self.model.feature_importances_
            # Normalize instance values
            normalized = (instance - instance.mean()) / (instance.std() + 1e-8)
            contributions = importances * normalized
        else:
            contributions = np.zeros(len(self.feature_names))
        
        exp_df = pd.DataFrame({
            'feature': self.feature_names,
            'value': instance,
            'shap_contribution': contributions
        })
        
        exp_df['abs_contribution'] = np.abs(exp_df['shap_contribution'])
        exp_df = exp_df.sort_values('abs_contribution', ascending=False).head(top_n)
        exp_df['direction'] = np.where(exp_df['shap_contribution'] > 0, 'Increases Churn Risk', 'Decreases Churn Risk')
        
        return exp_df
    
    def explain_customer(
        self,
        customer_data: pd.Series,
        preprocessor: Any,
        churn_prob: float,
        top_n: int = 10
    ) -> Dict[str, Any]:
        """
        Generate human-readable explanation for a customer's churn prediction.
        
        Args:
            customer_data: Single customer row (original features).
            preprocessor: Fitted preprocessor to transform data.
            churn_prob: Predicted churn probability.
            top_n: Number of top factors to show.
            
        Returns:
            Dictionary with explanation details.
        """
        # Transform customer data
        X_transformed = preprocessor.transform(customer_data.to_frame().T)
        
        # Get local explanation
        local_exp = self.get_local_explanation(X_transformed, 0, top_n)
        
        # Format top risk factors
        risk_factors = []
        protective_factors = []
        
        for _, row in local_exp.iterrows():
            factor = {
                'feature': row['feature'],
                'value': row['value'],
                'contribution': row['shap_contribution'],
                'direction': row['direction']
            }
            if row['direction'] == 'Increases Churn Risk':
                risk_factors.append(factor)
            else:
                protective_factors.append(factor)
        
        # Generate natural language explanation
        explanation_text = self._generate_explanation_text(
            customer_data, risk_factors, protective_factors, churn_prob
        )
        
        return {
            'churn_probability': churn_prob,
            'risk_level': self._get_risk_level(churn_prob),
            'top_risk_factors': risk_factors[:5],
            'top_protective_factors': protective_factors[:3],
            'explanation_text': explanation_text,
            'local_contributions': local_exp.to_dict('records')
        }
    
    def _generate_explanation_text(
        self,
        customer_data: pd.Series,
        risk_factors: List[Dict],
        protective_factors: List[Dict],
        churn_prob: float
    ) -> str:
        """Generate human-readable explanation."""
        texts = []
        
        texts.append(f"This customer has a {churn_prob:.1%} probability of churning.")
        
        if risk_factors:
            texts.append("\nKey factors increasing churn risk:")
            for factor in risk_factors[:3]:
                feat_name = self._format_feature_name(factor['feature'])
                feat_val = self._format_feature_value(factor['feature'], factor['value'])
                texts.append(f"  • {feat_name}: {feat_val}")
        
        if protective_factors:
            texts.append("\nFactors reducing churn risk:")
            for factor in protective_factors[:2]:
                feat_name = self._format_feature_name(factor['feature'])
                feat_val = self._format_feature_value(factor['feature'], factor['value'])
                texts.append(f"  • {feat_name}: {feat_val}")
        
        return "\n".join(texts)
    
    def _format_feature_name(self, feature: str) -> str:
        """Convert feature name to human-readable format."""
        # Remove preprocessing prefixes
        name = feature.replace('cat__', '').replace('num__', '')
        name = name.replace('_', ' ').title()
        return name
    
    def _format_feature_value(self, feature: str, value: float) -> str:
        """Format feature value for display."""
        if 'contract' in feature.lower():
            contract_map = {0: 'Month-to-month', 1: 'One year', 2: 'Two year'}
            return contract_map.get(int(value), str(value))
        elif 'payment' in feature.lower():
            return str(value)
        elif isinstance(value, float):
            return f"{value:.2f}"
        return str(value)
    
    def _get_risk_level(self, churn_prob: float) -> str:
        """Categorize risk level."""
        if churn_prob >= 0.7:
            return "Very High"
        elif churn_prob >= 0.5:
            return "High"
        elif churn_prob >= 0.3:
            return "Medium"
        else:
            return "Low"
    
    def plot_shap_summary(
        self, 
        X: np.ndarray, 
        save_path: Optional[str] = None,
        max_display: int = 20
    ) -> Any:
        """Plot SHAP summary plot (beeswarm)."""
        if not SHAP_AVAILABLE or self.explainer is None:
            logger.warning("SHAP not available for summary plot")
            return None
        
        try:
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X, feature_names=self.feature_names, 
                            max_display=max_display, show=False)
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
            
            return True
        except Exception as e:
            logger.warning(f"SHAP summary plot failed: {e}")
            return None
    
    def plot_shap_waterfall(
        self, 
        X: np.ndarray, 
        index: int = 0,
        save_path: Optional[str] = None,
        max_display: int = 15
    ) -> Any:
        """Plot SHAP waterfall plot for single prediction."""
        if not SHAP_AVAILABLE or self.explainer is None:
            return None
        
        try:
            instance = X[index:index+1]
            shap_values = self.explainer.shap_values(instance)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            import matplotlib.pyplot as plt
            plt.figure(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[0],
                    base_values=self.explainer.expected_value[1] if isinstance(self.explainer.expected_value, list) else self.explainer.expected_value,
                    data=instance[0],
                    feature_names=self.feature_names
                ),
                max_display=max_display,
                show=False
            )
            
            if save_path:
                plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
            
            return True
        except Exception as e:
            logger.warning(f"SHAP waterfall plot failed: {e}")
            return None


def explain_model_predictions(
    model: BaseEstimator,
    X: np.ndarray,
    feature_names: List[str],
    customer_data: pd.DataFrame = None,
    preprocessor: Any = None,
    churn_probs: np.ndarray = None
) -> Dict[str, Any]:
    """
    Comprehensive model explanation.
    
    Returns:
        Dictionary with global and local explanations.
    """
    explainer = ModelExplainer(model, feature_names)
    
    # Global importance
    global_importance = explainer.get_global_feature_importance(X, method='auto')
    
    # Local explanations for first few customers
    local_explanations = []
    n_local = min(5, X.shape[0]) if customer_data is not None else 0
    
    for i in range(n_local):
        if customer_data is not None and preprocessor is not None and churn_probs is not None:
            exp = explainer.explain_customer(
                customer_data.iloc[i], preprocessor, churn_probs[i]
            )
            local_explanations.append(exp)
    
    return {
        'global_importance': global_importance.to_dict('records'),
        'local_explanations': local_explanations,
        'explainer': explainer
    }


if __name__ == "__main__":
    print("Explainability module ready.")
    print("Use with trained models and feature names.")