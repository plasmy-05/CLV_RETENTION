"""
Customer Lifetime Value (CLV) calculation module.
Implements transparent, assumption-based CLV estimation with sensitivity analysis.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
import warnings

from config import CLVConfig, DATA_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


@dataclass
class CLVAssumptions:
    """Configurable CLV calculation assumptions."""
    gross_margin_pct: float = CLVConfig.gross_margin_pct
    discount_rate_annual: float = CLVConfig.discount_rate_annual
    servicing_cost_monthly: float = CLVConfig.servicing_cost_monthly
    time_horizon_months: int = CLVConfig.time_horizon_months
    monthly_churn_hazard: float = None  # Will be calculated from data
    
    def to_dict(self) -> Dict:
        return {
            'gross_margin_pct': self.gross_margin_pct,
            'discount_rate_annual': self.discount_rate_annual,
            'servicing_cost_monthly': self.servicing_cost_monthly,
            'time_horizon_months': self.time_horizon_months,
            'monthly_churn_hazard': self.monthly_churn_hazard
        }


class CLVCalculator:
    """
    Customer Lifetime Value calculator using multiple methodologies.
    
    Primary method: Contribution-based CLV
    CLV = Monthly Revenue × Gross Margin × Expected Lifetime (months)
    
    Expected Lifetime = 1 / Monthly Churn Hazard (for geometric survival)
    Or: Sum of discounted retention probabilities over time horizon
    """
    
    def __init__(self, assumptions: Optional[CLVAssumptions] = None):
        self.assumptions = assumptions or CLVAssumptions()
        self.clv_results = None
        self.portfolio_summary = None
    
    def calculate_monthly_churn_hazard(
        self, 
        churn_probability: float, 
        tenure_months: int
    ) -> float:
        """
        Convert predicted churn probability to monthly churn hazard.
        
        If the model predicts probability of churning within the observation window,
        we need to convert to a monthly hazard rate.
        
        Assumption: The observation window is the customer's tenure.
        If a customer with tenure T has churn probability p, then:
        p = 1 - (1 - h)^T  where h is monthly hazard
        So: h = 1 - (1 - p)^(1/T)
        
        For new customers (tenure=0), use population average or a default.
        """
        if tenure_months <= 0:
            # Default monthly hazard for new customers
            return 0.03  # 3% monthly churn = ~30% annual
        
        # Cap churn probability to avoid numerical issues
        p = np.clip(churn_probability, 0.001, 0.999)
        
        # Convert to monthly hazard
        monthly_hazard = 1 - (1 - p) ** (1 / tenure_months)
        
        # Reasonable bounds
        return np.clip(monthly_hazard, 0.001, 0.5)
    
    def expected_lifetime_geometric(self, monthly_hazard: float) -> float:
        """
        Expected lifetime under geometric survival model.
        
        E[Lifetime] = 1 / h  (in months)
        
        This assumes constant monthly churn hazard.
        """
        if monthly_hazard <= 0:
            return self.assumptions.time_horizon_months
        return min(1 / monthly_hazard, self.assumptions.time_horizon_months)
    
    def expected_lifetime_discounted(
        self, 
        monthly_hazard: float, 
        discount_rate_monthly: float
    ) -> float:
        """
        Expected discounted lifetime (present value of survival).
        
        Sum_{t=1}^{horizon} (1-h)^t / (1+r)^t
        = Sum_{t=1}^{horizon} ((1-h)/(1+r))^t
        """
        if monthly_hazard <= 0:
            # No churn, just discount
            return sum(1 / (1 + discount_rate_monthly) ** t 
                      for t in range(1, self.assumptions.time_horizon_months + 1))
        
        survival_factor = (1 - monthly_hazard) / (1 + discount_rate_monthly)
        
        if survival_factor >= 1:
            return self.assumptions.time_horizon_months
        
        # Geometric series sum
        return survival_factor * (1 - survival_factor ** self.assumptions.time_horizon_months) / (1 - survival_factor)
    
    def calculate_clv_simple(
        self,
        monthly_revenue: float,
        monthly_churn_hazard: float
    ) -> float:
        """
        Simple CLV: Monthly Revenue × Gross Margin × Expected Lifetime.
        """
        expected_months = self.expected_lifetime_geometric(monthly_churn_hazard)
        monthly_margin = monthly_revenue * self.assumptions.gross_margin_pct
        monthly_net = monthly_margin - self.assumptions.servicing_cost_monthly
        
        # No negative CLV
        monthly_net = max(monthly_net, 0)
        
        return monthly_net * expected_months
    
    def calculate_clv_discounted(
        self,
        monthly_revenue: float,
        monthly_churn_hazard: float
    ) -> float:
        """
        Discounted CLV with time value of money.
        """
        discount_monthly = (1 + self.assumptions.discount_rate_annual) ** (1/12) - 1
        expected_months = self.expected_lifetime_discounted(monthly_churn_hazard, discount_monthly)
        monthly_margin = monthly_revenue * self.assumptions.gross_margin_pct
        monthly_net = monthly_margin - self.assumptions.servicing_cost_monthly
        
        return monthly_net * expected_months
    
    def calculate_clv_survival_curve(
        self,
        monthly_revenue: float,
        churn_probability: float,
        tenure: int
    ) -> float:
        """
        CLV using discrete survival curve.
        
        For each future month t:
        - Probability alive at month t = (1 - h)^t
        - Revenue at month t = monthly_revenue * margin - servicing_cost
        - Discounted to present value
        """
        discount_monthly = (1 + self.assumptions.discount_rate_annual) ** (1/12) - 1
        monthly_hazard = self.calculate_monthly_churn_hazard(churn_probability, tenure)
        
        monthly_margin = monthly_revenue * self.assumptions.gross_margin_pct
        monthly_net = monthly_margin - self.assumptions.servicing_cost_monthly
        
        clv = 0
        for t in range(1, self.assumptions.time_horizon_months + 1):
            # Probability customer survives to month t
            prob_alive = (1 - monthly_hazard) ** t
            # Discounted contribution
            pv_factor = 1 / (1 + discount_monthly) ** t
            clv += prob_alive * monthly_net * pv_factor
        
        return clv
    
    def calculate_customer_clv(
        self,
        row: pd.Series,
        churn_probability: float,
        method: str = 'discounted'
    ) -> float:
        """
        Calculate CLV for a single customer.
        
        Args:
            row: Customer data row with MonthlyCharges, tenure, etc.
            churn_probability: Predicted churn probability from model.
            method: 'simple', 'discounted', or 'survival'
            
        Returns:
            Estimated CLV.
        """
        monthly_revenue = row.get('MonthlyCharges', 0)
        tenure = row.get('tenure', 0)
        
        if monthly_revenue <= 0:
            return 0.0
        
        monthly_hazard = self.calculate_monthly_churn_hazard(churn_probability, tenure)
        
        if method == 'simple':
            return self.calculate_clv_simple(monthly_revenue, monthly_hazard)
        elif method == 'discounted':
            return self.calculate_clv_discounted(monthly_revenue, monthly_hazard)
        elif method == 'survival':
            return self.calculate_clv_survival_curve(monthly_revenue, churn_probability, tenure)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def calculate_portfolio_clv(
        self,
        df: pd.DataFrame,
        churn_probabilities: np.ndarray,
        method: str = 'discounted'
    ) -> pd.DataFrame:
        """
        Calculate CLV for entire portfolio.
        
        Args:
            df: Customer DataFrame.
            churn_probabilities: Array of predicted churn probabilities.
            method: CLV calculation method.
            
        Returns:
            DataFrame with CLV columns added.
        """
        results = df.copy()
        results['predicted_churn_prob'] = churn_probabilities
        
        # Calculate CLV for each customer
        clv_values = []
        monthly_hazards = []
        
        for idx, row in results.iterrows():
            churn_prob = churn_probabilities[idx]
            tenure = row.get('tenure', 0)
            
            hazard = self.calculate_monthly_churn_hazard(churn_prob, tenure)
            monthly_hazards.append(hazard)
            
            clv = self.calculate_customer_clv(row, churn_prob, method)
            clv_values.append(clv)
        
        results['monthly_churn_hazard'] = monthly_hazards
        results['estimated_clv'] = clv_values
        results['clv_method'] = method
        
        # Add assumption columns for transparency
        results['assumed_gross_margin_pct'] = self.assumptions.gross_margin_pct
        results['assumed_discount_rate_annual'] = self.assumptions.discount_rate_annual
        results['assumed_servicing_cost_monthly'] = self.assumptions.servicing_cost_monthly
        results['assumed_time_horizon_months'] = self.assumptions.time_horizon_months
        
        self.clv_results = results
        return results
    
    def get_portfolio_summary(self, clv_df: pd.DataFrame = None) -> Dict[str, Any]:
        """Get portfolio-level CLV summary statistics."""
        df = clv_df if clv_df is not None else self.clv_results
        if df is None:
            return {}
        
        clv_col = 'estimated_clv'
        if clv_col not in df.columns:
            return {}
        
        summary = {
            'total_customers': len(df),
            'total_estimated_clv': df[clv_col].sum(),
            'mean_clv': df[clv_col].mean(),
            'median_clv': df[clv_col].median(),
            'std_clv': df[clv_col].std(),
            'min_clv': df[clv_col].min(),
            'max_clv': df[clv_col].max(),
            'clv_by_churn_status': {},
            'top_10_customers': []
        }
        
        # By actual churn status (if available)
        if 'Churn' in df.columns:
            for status in [0, 1]:
                subset = df[df['Churn'] == status]
                if len(subset) > 0:
                    summary['clv_by_churn_status'][status] = {
                        'count': len(subset),
                        'mean_clv': subset[clv_col].mean(),
                        'median_clv': subset[clv_col].median(),
                        'total_clv': subset[clv_col].sum()
                    }
        
        # Top 10 customers by CLV
        top_10 = df.nlargest(10, clv_col)[
            ['customerID', 'MonthlyCharges', 'tenure', 'predicted_churn_prob', clv_col]
        ].to_dict('records')
        summary['top_10_customers'] = top_10
        
        self.portfolio_summary = summary
        return summary
    
    def sensitivity_analysis(
        self,
        df: pd.DataFrame,
        churn_probabilities: np.ndarray,
        param_ranges: Dict[str, Tuple[float, float]] = None,
        n_steps: int = 10
    ) -> pd.DataFrame:
        """
        Perform sensitivity analysis on CLV assumptions.
        
        Args:
            df: Customer DataFrame.
            churn_probabilities: Predicted churn probabilities.
            param_ranges: Dict of parameter -> (min, max) ranges.
            n_steps: Number of steps for each parameter.
            
        Returns:
            DataFrame with sensitivity results.
        """
        if param_ranges is None:
            param_ranges = {
                'gross_margin_pct': CLVConfig.margin_range,
                'discount_rate_annual': CLVConfig.discount_range,
                'time_horizon_months': CLVConfig.horizon_range,
                'servicing_cost_monthly': (0, 20)
            }
        
        # Base assumptions
        base_assumptions = self.assumptions.to_dict()
        
        results = []
        
        for param, (min_val, max_val) in param_ranges.items():
            if param not in base_assumptions:
                continue
            
            for val in np.linspace(min_val, max_val, n_steps):
                # Create modified assumptions
                test_assumptions = CLVAssumptions(**{**base_assumptions, param: val})
                test_calculator = CLVCalculator(test_assumptions)
                
                # Calculate portfolio CLV
                clv_df = test_calculator.calculate_portfolio_clv(df, churn_probabilities)
                summary = test_calculator.get_portfolio_summary(clv_df)
                
                results.append({
                    'parameter': param,
                    'value': val,
                    'total_clv': summary.get('total_estimated_clv', 0),
                    'mean_clv': summary.get('mean_clv', 0),
                    'median_clv': summary.get('median_clv', 0)
                })
        
        return pd.DataFrame(results)
    
    def scenario_analysis(
        self,
        df: pd.DataFrame,
        churn_probabilities: np.ndarray,
        scenarios: Dict[str, Dict] = None
    ) -> pd.DataFrame:
        """
        Run CLV calculation under different business scenarios.
        
        Args:
            df: Customer DataFrame.
            churn_probabilities: Predicted churn probabilities.
            scenarios: Dict of scenario_name -> assumption overrides.
            
        Returns:
            DataFrame with scenario results.
        """
        if scenarios is None:
            scenarios = {
                'conservative': {
                    'gross_margin_pct': 0.20,
                    'discount_rate_annual': 0.15,
                    'servicing_cost_monthly': 10,
                    'time_horizon_months': 12
                },
                'base': {
                    'gross_margin_pct': 0.30,
                    'discount_rate_annual': 0.10,
                    'servicing_cost_monthly': 5,
                    'time_horizon_months': 24
                },
                'optimistic': {
                    'gross_margin_pct': 0.40,
                    'discount_rate_annual': 0.05,
                    'servicing_cost_monthly': 2,
                    'time_horizon_months': 36
                }
            }
        
        results = []
        
        for scenario_name, overrides in scenarios.items():
            assumptions = CLVAssumptions(**{**self.assumptions.to_dict(), **overrides})
            calculator = CLVCalculator(assumptions)
            
            clv_df = calculator.calculate_portfolio_clv(df, churn_probabilities)
            summary = calculator.get_portfolio_summary(clv_df)
            
            results.append({
                'scenario': scenario_name,
                **overrides,
                'total_clv': summary.get('total_estimated_clv', 0),
                'mean_clv': summary.get('mean_clv', 0),
                'median_clv': summary.get('median_clv', 0)
            })
        
        return pd.DataFrame(results)


def calculate_clv_portfolio(
    df: pd.DataFrame,
    churn_probabilities: np.ndarray,
    assumptions: Optional[CLVAssumptions] = None,
    method: str = 'discounted'
) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to calculate CLV for a portfolio.
    
    Returns:
        Tuple of (customer_clv_dataframe, portfolio_summary)
    """
    calculator = CLVCalculator(assumptions)
    clv_df = calculator.calculate_portfolio_clv(df, churn_probabilities, method)
    summary = calculator.get_portfolio_summary(clv_df)
    return clv_df, summary


def calculate_clv_simple(data: pd.DataFrame, assumptions: Dict) -> pd.DataFrame:
    """
    Convenience function for simple CLV calculation (used by dashboard).
    
    Args:
        data: Customer DataFrame with MonthlyCharges, tenure, predicted_churn_prob
        assumptions: Dict with gross_margin_pct, discount_rate_annual, servicing_cost_monthly, 
                     time_horizon_months, recoverable_clv_pct
                     
    Returns:
        DataFrame with estimated_clv column added
    """
    df = data.copy()
    
    if 'MonthlyCharges' not in df.columns:
        df['MonthlyCharges'] = 0
    if 'tenure' not in df.columns:
        df['tenure'] = 0
    if 'predicted_churn_prob' not in df.columns:
        df['predicted_churn_prob'] = 0.3
    
    gross_margin = assumptions.get('gross_margin_pct', 0.30)
    discount_rate = assumptions.get('discount_rate_annual', 0.10)
    servicing_cost = assumptions.get('servicing_cost_monthly', 5.0)
    time_horizon = assumptions.get('time_horizon_months', 24)
    
    monthly_margin = df['MonthlyCharges'] * gross_margin
    monthly_net = monthly_margin - servicing_cost
    monthly_net = monthly_net.clip(lower=0)
    
    def calc_hazard(row):
        churn_prob = row['predicted_churn_prob']
        tenure = row['tenure']
        if tenure <= 0:
            return 0.03
        p = np.clip(churn_prob, 0.001, 0.999)
        return float(np.clip(1 - (1 - p) ** (1 / tenure), 0.001, 0.5))
    
    df['monthly_churn_hazard'] = df.apply(calc_hazard, axis=1)
    df['expected_lifetime_months'] = (1 / df['monthly_churn_hazard']).clip(upper=time_horizon)
    df['estimated_clv'] = monthly_net * df['expected_lifetime_months']
    
    return df


if __name__ == "__main__":
    print("CLV Calculator module ready.")
    print("Use with customer data and churn predictions.")