"""
Customer Value-Risk Segmentation module.
Segments customers by CLV (value) and churn probability (risk).
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging

from config import SEGMENTATION_CONFIG, RETENTION_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SegmentationThresholds:
    """Thresholds for value-risk segmentation."""
    clv_threshold: float
    churn_risk_threshold: float
    clv_method: str
    churn_method: str


class CustomerSegmenter:
    """
    Segments customers into four value-risk quadrants:
    1. High Value + High Risk (Priority Retention)
    2. High Value + Low Risk (Loyalty Management)
    3. Low Value + High Risk (Low-cost Retention)
    4. Low Value + Low Risk (Standard Engagement)
    """
    
    def __init__(self, config: SEGMENTATION_CONFIG = SEGMENTATION_CONFIG):
        self.config = config
        self.thresholds = None
        self.segment_stats = None
    
    def calculate_thresholds(
        self, 
        clv_values: np.ndarray, 
        churn_probabilities: np.ndarray
    ) -> SegmentationThresholds:
        """Calculate segmentation thresholds based on configuration."""
        
        # CLV threshold
        if self.config.clv_threshold_method == "median":
            clv_thresh = np.median(clv_values)
        elif self.config.clv_threshold_method == "percentile":
            clv_thresh = np.percentile(clv_values, self.config.clv_percentile * 100)
        elif self.config.clv_threshold_method == "absolute":
            clv_thresh = self.config.clv_absolute_threshold
        else:
            clv_thresh = np.median(clv_values)
        
        # Churn risk threshold
        if self.config.churn_risk_threshold_method == "percentile":
            churn_thresh = np.percentile(churn_probabilities, self.config.churn_risk_percentile * 100)
        elif self.config.churn_risk_threshold_method == "absolute":
            churn_thresh = self.config.churn_risk_absolute_threshold
        else:
            churn_thresh = np.percentile(churn_probabilities, 70)
        
        self.thresholds = SegmentationThresholds(
            clv_threshold=clv_thresh,
            churn_risk_threshold=churn_thresh,
            clv_method=self.config.clv_threshold_method,
            churn_method=self.config.churn_risk_threshold_method
        )
        
        logger.info(f"Segmentation thresholds: CLV={clv_thresh:.2f}, Churn Risk={churn_thresh:.3f}")
        return self.thresholds
    
    def segment_customers(
        self,
        df: pd.DataFrame,
        clv_column: str = 'estimated_clv',
        churn_prob_column: str = 'predicted_churn_prob',
        thresholds: Optional[SegmentationThresholds] = None
    ) -> pd.DataFrame:
        """
        Segment customers into value-risk quadrants.
        
        Args:
            df: Customer DataFrame with CLV and churn probability columns.
            clv_column: Name of CLV column.
            churn_prob_column: Name of churn probability column.
            thresholds: Pre-calculated thresholds (optional).
            
        Returns:
            DataFrame with segment column added.
        """
        if thresholds is None:
            thresholds = self.calculate_thresholds(
                df[clv_column].values, df[churn_prob_column].values
            )
        
        result = df.copy()
        
        # Create segment labels
        high_value = result[clv_column] >= thresholds.clv_threshold
        high_risk = result[churn_prob_column] >= thresholds.churn_risk_threshold
        
        conditions = [
            high_value & high_risk,
            high_value & ~high_risk,
            ~high_value & high_risk,
            ~high_value & ~high_risk
        ]
        
        choices = [
            'high_value_high_risk',
            'high_value_low_risk',
            'low_value_high_risk',
            'low_value_low_risk'
        ]
        
        result['value_risk_segment'] = np.select(conditions, choices, default='unknown')
        
        # Add human-readable labels
        label_map = self.config.segment_labels
        result['segment_label'] = result['value_risk_segment'].map(label_map)
        
        # Add threshold info
        result['clv_threshold'] = thresholds.clv_threshold
        result['churn_risk_threshold'] = thresholds.churn_risk_threshold
        
        self.segment_stats = self._calculate_segment_stats(result)
        
        return result
    
    def _calculate_segment_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate statistics for each segment."""
        stats = {}
        
        for segment in ['high_value_high_risk', 'high_value_low_risk', 
                       'low_value_high_risk', 'low_value_low_risk']:
            subset = df[df['value_risk_segment'] == segment]
            
            if len(subset) == 0:
                stats[segment] = {'count': 0}
                continue
            
            stats[segment] = {
                'count': len(subset),
                'percentage': len(subset) / len(df) * 100,
                'mean_clv': subset['estimated_clv'].mean() if 'estimated_clv' in subset.columns else 0,
                'median_clv': subset['estimated_clv'].median() if 'estimated_clv' in subset.columns else 0,
                'total_clv': subset['estimated_clv'].sum() if 'estimated_clv' in subset.columns else 0,
                'mean_churn_prob': subset['predicted_churn_prob'].mean() if 'predicted_churn_prob' in subset.columns else 0,
                'mean_monthly_charges': subset['MonthlyCharges'].mean() if 'MonthlyCharges' in subset.columns else 0,
                'mean_tenure': subset['tenure'].mean() if 'tenure' in subset.columns else 0,
                'churn_rate_actual': subset['Churn'].mean() if 'Churn' in subset.columns else None
            }
        
        return stats
    
    def get_segment_summary(self) -> Dict[str, Any]:
        """Get segment statistics summary."""
        return self.segment_stats or {}
    
    def get_priority_customers(
        self, 
        df: pd.DataFrame, 
        segment: str = 'high_value_high_risk',
        top_n: int = None
    ) -> pd.DataFrame:
        """Get customers in a specific segment, optionally top N by CLV."""
        subset = df[df['value_risk_segment'] == segment].copy()
        
        if 'estimated_clv' in subset.columns:
            subset = subset.sort_values('estimated_clv', ascending=False)
        
        if top_n:
            subset = subset.head(top_n)
        
        return subset


def segment_customers(
    df: pd.DataFrame,
    clv_column: str = 'estimated_clv',
    churn_prob_column: str = 'predicted_churn_prob',
    config: SEGMENTATION_CONFIG = SEGMENTATION_CONFIG
) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to segment customers.
    
    Returns:
        Tuple of (segmented_dataframe, segment_stats)
    """
    segmenter = CustomerSegmenter(config)
    segmented = segmenter.segment_customers(df, clv_column, churn_prob_column)
    stats = segmenter.get_segment_summary()
    return segmented, stats


class RetentionSegmenter:
    """
    Advanced segmentation for retention strategy assignment.
    """
    
    def __init__(self):
        self.segment_strategies = {
            'high_value_high_risk': {
                'priority': 1,
                'strategy': 'personalized_retention',
                'intervention_types': ['discount_20', 'premium_support', 'contract_upgrade'],
                'max_cost_pct_clv': 0.20,  # Max 20% of CLV
                'description': 'Highest priority. Personalized outreach with significant offers.'
            },
            'high_value_low_risk': {
                'priority': 2,
                'strategy': 'loyalty_management',
                'intervention_types': ['loyalty_reward', 'service_improvement'],
                'max_cost_pct_clv': 0.05,
                'description': 'Valuable loyal customers. Focus on relationship deepening.'
            },
            'low_value_high_risk': {
                'priority': 3,
                'strategy': 'low_cost_automation',
                'intervention_types': ['discount_10', 'no_intervention'],
                'max_cost_pct_clv': 0.10,
                'description': 'At risk but low value. Automated, low-cost interventions only.'
            },
            'low_value_low_risk': {
                'priority': 4,
                'strategy': 'standard_engagement',
                'intervention_types': ['no_intervention'],
                'max_cost_pct_clv': 0.0,
                'description': 'Low priority. Standard engagement, no special retention spend.'
            }
        }
    
    def assign_retention_strategy(
        self, 
        df: pd.DataFrame,
        segment_column: str = 'value_risk_segment'
    ) -> pd.DataFrame:
        """Assign retention strategy based on segment."""
        result = df.copy()
        
        if segment_column not in result.columns:
            logger.warning(f"Segment column {segment_column} not found")
            return result
        
        # Map strategies
        strategy_map = {k: v['strategy'] for k, v in self.segment_strategies.items()}
        priority_map = {k: v['priority'] for k, v in self.segment_strategies.items()}
        intervention_map = {k: v['intervention_types'] for k, v in self.segment_strategies.items()}
        max_cost_map = {k: v['max_cost_pct_clv'] for k, v in self.segment_strategies.items()}
        desc_map = {k: v['description'] for k, v in self.segment_strategies.items()}
        
        result['retention_strategy'] = result[segment_column].map(strategy_map)
        result['retention_priority'] = result[segment_column].map(priority_map)
        result['recommended_interventions'] = result[segment_column].map(intervention_map)
        result['max_retention_cost_pct'] = result[segment_column].map(max_cost_map)
        result['segment_description'] = result[segment_column].map(desc_map)
        
        return result
    
    def get_playbook(self) -> Dict:
        """Get the retention playbook."""
        return self.segment_strategies


if __name__ == "__main__":
    print("Customer Segmentation module ready.")
    print("Use with CLV and churn probability data.")