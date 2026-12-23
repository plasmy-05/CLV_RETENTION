"""
Retention Strategy and Economic Justification Engine.
Calculates expected net benefit of retention interventions per customer.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging

from config import RETENTION_CONFIG, CLVConfig
from src.customer_segmentation import RetentionSegmenter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class InterventionEconomics:
    """Economic analysis of a retention intervention for a customer."""
    customer_id: str
    intervention_name: str
    intervention_cost: float
    churn_probability: float
    estimated_clv: float
    recoverable_clv: float
    success_probability: float
    expected_retention_benefit: float
    expected_net_benefit: float
    recommended: bool
    reason: str


class RetentionEngine:
    """
    Retention decision engine that calculates economically justified interventions.
    
    Core formula:
    Expected Retention Benefit = Churn Prob × Recoverable CLV × Success Probability
    Expected Net Benefit = Expected Retention Benefit - Intervention Cost
    
    Recommend intervention if Expected Net Benefit > 0
    """
    
    def __init__(
        self,
        interventions: Dict = None,
        default_success_rate: float = 0.30,
        recoverable_clv_pct: float = 0.80
    ):
        self.interventions = interventions or RETENTION_CONFIG.interventions
        self.default_success_rate = default_success_rate
        self.recoverable_clv_pct = recoverable_clv_pct  # % of CLV recoverable if retained
        self.segmenter = RetentionSegmenter()
    
    def calculate_intervention_cost(
        self, 
        intervention_key: str, 
        monthly_charges: float,
        duration_months: int = None
    ) -> float:
        """Calculate total cost of an intervention."""
        if intervention_key not in self.interventions:
            return 0.0
        
        intervention = self.interventions[intervention_key]
        cost_monthly = intervention['cost_monthly']
        duration = duration_months or intervention['duration_months']
        
        # Handle percentage-based costs (e.g., discount)
        if isinstance(cost_monthly, float) and cost_monthly < 1 and intervention_key.startswith('discount'):
            cost_monthly = monthly_charges * cost_monthly
        
        # Negative cost means revenue increase (e.g., contract upgrade)
        return cost_monthly * duration
    
    def calculate_expected_benefit(
        self,
        churn_prob: float,
        clv: float,
        intervention_key: str,
        success_prob: float = None
    ) -> Tuple[float, float]:
        """
        Calculate expected retention benefit and net benefit.
        
        Returns:
            (expected_retention_benefit, expected_net_benefit)
        """
        if intervention_key not in self.interventions:
            return 0.0, 0.0
        
        intervention = self.interventions[intervention_key]
        success_p = success_prob or intervention['success_probability']
        
        # Recoverable CLV (not all CLV is recoverable - some costs are sunk)
        recoverable_clv = clv * self.recoverable_clv_pct
        
        # Expected benefit if intervention succeeds
        expected_retention_benefit = churn_prob * recoverable_clv * success_p
        
        # Intervention cost (will be calculated per customer)
        # For now, return the benefit component
        return expected_retention_benefit, recoverable_clv
    
    def evaluate_customer_interventions(
        self,
        customer_row: pd.Series,
        churn_prob: float,
        clv: float
    ) -> List[InterventionEconomics]:
        """
        Evaluate all interventions for a single customer.
        
        Returns:
            List of InterventionEconomics sorted by net benefit.
        """
        customer_id = customer_row.get('customerID', 'Unknown')
        monthly_charges = customer_row.get('MonthlyCharges', 0)
        
        results = []
        
        for int_key, intervention in self.interventions.items():
            if int_key == 'no_intervention':
                results.append(InterventionEconomics(
                    customer_id=customer_id,
                    intervention_name=intervention['name'],
                    intervention_cost=0.0,
                    churn_probability=churn_prob,
                    estimated_clv=clv,
                    recoverable_clv=clv * self.recoverable_clv_pct,
                    success_probability=0.0,
                    expected_retention_benefit=0.0,
                    expected_net_benefit=0.0,
                    recommended=False,
                    reason="Baseline: no intervention"
                ))
                continue
            
            # Calculate costs
            total_cost = self.calculate_intervention_cost(int_key, monthly_charges)
            
            # Calculate benefits
            success_p = intervention['success_probability']
            recoverable_clv = clv * self.recoverable_clv_pct
            expected_benefit = churn_prob * recoverable_clv * success_p
            net_benefit = expected_benefit - total_cost
            
            # Determine recommendation
            recommended = net_benefit > 0
            
            if recommended:
                reason = f"Positive net benefit: ${net_benefit:.2f}"
            else:
                reason = f"Negative net benefit: ${net_benefit:.2f} (cost: ${total_cost:.2f} > benefit: ${expected_benefit:.2f})"
            
            results.append(InterventionEconomics(
                customer_id=customer_id,
                intervention_name=intervention['name'],
                intervention_cost=total_cost,
                churn_probability=churn_prob,
                estimated_clv=clv,
                recoverable_clv=recoverable_clv,
                success_probability=success_p,
                expected_retention_benefit=expected_benefit,
                expected_net_benefit=net_benefit,
                recommended=recommended,
                reason=reason
            ))
        
        # Sort by net benefit descending
        results.sort(key=lambda x: x.expected_net_benefit, reverse=True)
        return results
    
    def get_best_intervention(
        self,
        customer_row: pd.Series,
        churn_prob: float,
        clv: float
    ) -> InterventionEconomics:
        """Get the best intervention for a customer."""
        evaluations = self.evaluate_customer_interventions(customer_row, churn_prob, clv)
        return evaluations[0]  # Already sorted by net benefit
    
    def generate_retention_plan(
        self,
        df: pd.DataFrame,
        churn_prob_column: str = 'predicted_churn_prob',
        clv_column: str = 'estimated_clv',
        segment_column: str = 'value_risk_segment'
    ) -> pd.DataFrame:
        """
        Generate complete retention plan for all customers.
        
        Returns:
            DataFrame with recommended interventions and economics.
        """
        results = []
        
        for idx, row in df.iterrows():
            churn_prob = row.get(churn_prob_column, 0)
            clv = row.get(clv_column, 0)
            
            if clv <= 0:
                # Skip customers with no/negative CLV
                best = InterventionEconomics(
                    customer_id=row.get('customerID', 'Unknown'),
                    intervention_name='No Intervention (CLV ≤ 0)',
                    intervention_cost=0.0,
                    churn_probability=churn_prob,
                    estimated_clv=clv,
                    recoverable_clv=0.0,
                    success_probability=0.0,
                    expected_retention_benefit=0.0,
                    expected_net_benefit=0.0,
                    recommended=False,
                    reason="CLV is zero or negative"
                )
                results.append(best)
                continue
            
            best = self.get_best_intervention(row, churn_prob, clv)
            results.append(best)
        
        # Convert to DataFrame
        plan_df = pd.DataFrame([{
            'customerID': r.customer_id,
            'recommended_intervention': r.intervention_name,
            'intervention_cost': r.intervention_cost,
            'churn_probability': r.churn_probability,
            'estimated_clv': r.estimated_clv,
            'recoverable_clv': r.recoverable_clv,
            'success_probability': r.success_probability,
            'expected_retention_benefit': r.expected_retention_benefit,
            'expected_net_benefit': r.expected_net_benefit,
            'recommended': r.recommended,
            'reason': r.reason
        } for r in results])
        
        # Merge with original data
        output = df.merge(plan_df, on='customerID', how='left')
        
        return output
    
    def generate_action_report(
        self,
        df: pd.DataFrame,
        min_net_benefit: float = 0,
        max_budget: float = None
    ) -> pd.DataFrame:
        """
        Generate prioritized retention action report.
        
        Args:
            df: DataFrame with retention plan.
            min_net_benefit: Minimum net benefit to include.
            max_budget: Optional total budget constraint.
            
        Returns:
            Prioritized action report DataFrame.
        """
        # Filter recommended interventions with positive net benefit
        actionable = df[
            (df['recommended'] == True) & 
            (df['expected_net_benefit'] >= min_net_benefit)
        ].copy()
        
        # Sort by priority: highest net benefit per dollar spent
        actionable['benefit_cost_ratio'] = np.where(
            actionable['intervention_cost'] > 0,
            actionable['expected_retention_benefit'] / actionable['intervention_cost'],
            np.inf
        )
        
        # Handle missing retention_priority column
        if 'retention_priority' in actionable.columns:
            actionable = actionable.sort_values(
                ['retention_priority', 'expected_net_benefit'], 
                ascending=[True, False]
            )
        else:
            actionable = actionable.sort_values(
                'expected_net_benefit', 
                ascending=False
            )
        
        # Apply budget constraint if specified
        if max_budget is not None:
            actionable['cumulative_cost'] = actionable['intervention_cost'].cumsum()
            actionable = actionable[actionable['cumulative_cost'] <= max_budget]
        
        return actionable
    
    def calculate_portfolio_impact(self, action_report: pd.DataFrame) -> Dict:
        """Calculate total portfolio impact of retention actions."""
        if len(action_report) == 0:
            return {
                'total_intervention_cost': 0,
                'total_expected_benefit': 0,
                'total_net_benefit': 0,
                'customers_targeted': 0,
                'expected_churn_prevented': 0
            }
        
        # Expected churns prevented = sum of (churn_prob * success_prob)
        expected_prevented = (
            action_report['churn_probability'] * action_report['success_probability']
        ).sum()
        
        return {
            'total_intervention_cost': action_report['intervention_cost'].sum(),
            'total_expected_benefit': action_report['expected_retention_benefit'].sum(),
            'total_net_benefit': action_report['expected_net_benefit'].sum(),
            'customers_targeted': len(action_report),
            'expected_churn_prevented': expected_prevented,
            'roi': (action_report['expected_net_benefit'].sum() / 
                   action_report['intervention_cost'].sum() 
                   if action_report['intervention_cost'].sum() > 0 else 0)
        }


def run_retention_analysis(
    df: pd.DataFrame,
    churn_prob_column: str = 'predicted_churn_prob',
    clv_column: str = 'estimated_clv',
    segment_column: str = 'value_risk_segment',
    interventions: Dict = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Run complete retention analysis.
    
    Returns:
        Tuple of (full_plan_df, action_report_df, portfolio_impact)
    """
    # Assign retention strategies based on segments
    segmenter = RetentionSegmenter()
    df = segmenter.assign_retention_strategy(df, segment_column)
    
    # Generate retention plan
    engine = RetentionEngine(interventions)
    full_plan = engine.generate_retention_plan(df, churn_prob_column, clv_column)
    
    # Generate action report
    action_report = engine.generate_action_report(full_plan)
    
    # Calculate portfolio impact
    impact = engine.calculate_portfolio_impact(action_report)
    
    return full_plan, action_report, impact


if __name__ == "__main__":
    print("Retention Engine module ready.")
    print("Use with segmented customer data and CLV predictions.")