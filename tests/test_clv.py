"""
Unit tests for CLV calculation.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.clv_calculator import (
    CLVCalculator, CLVAssumptions, calculate_clv_portfolio
)


class TestCLVCalculator:
    """Test CLV calculation functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data with predictions."""
        np.random.seed(42)
        n = 100
        
        data = {
            'customerID': [f'CUST_{i:04d}' for i in range(n)],
            'MonthlyCharges': np.random.uniform(20, 120, n).round(2),
            'tenure': np.random.randint(1, 72, n),
            'predicted_churn_prob': np.random.beta(2, 5, n),  # Skewed toward low churn
            'Churn': np.random.choice([0, 1], n, p=[0.73, 0.27])
        }
        
        return pd.DataFrame(data)
    
    @pytest.fixture
    def assumptions(self):
        """Default assumptions."""
        return CLVAssumptions(
            gross_margin_pct=0.30,
            discount_rate_annual=0.10,
            servicing_cost_monthly=5.0,
            time_horizon_months=24
        )
    
    def test_monthly_churn_hazard(self, assumptions):
        """Test monthly churn hazard calculation."""
        calc = CLVCalculator(assumptions)
        
        # High churn prob, low tenure -> high hazard
        hazard = calc.calculate_monthly_churn_hazard(0.8, 6)
        assert 0.001 <= hazard <= 0.5
        
        # Low churn prob, high tenure -> low hazard
        hazard = calc.calculate_monthly_churn_hazard(0.1, 48)
        assert 0.001 <= hazard <= 0.5
        
        # Tenure 0 -> default
        hazard = calc.calculate_monthly_churn_hazard(0.5, 0)
        assert hazard == 0.03
    
    def test_expected_lifetime(self, assumptions):
        """Test expected lifetime calculation."""
        calc = CLVCalculator(assumptions)
        
        # High hazard -> short lifetime
        lifetime = calc.expected_lifetime_geometric(0.1)  # 10% monthly
        assert abs(lifetime - 10) < 1  # ~10 months
        
        # Low hazard -> long lifetime (capped at horizon)
        lifetime = calc.expected_lifetime_geometric(0.01)  # 1% monthly
        assert lifetime == 24  # Capped at time_horizon
        
        # Zero hazard -> horizon
        lifetime = calc.expected_lifetime_geometric(0.0)
        assert lifetime == 24
    
    def test_calculate_clv_simple(self, assumptions):
        """Test simple CLV calculation."""
        calc = CLVCalculator(assumptions)
        
        # $100/month, 30% margin, $5 servicing = $25 net/month
        # 5% monthly hazard -> 20 months expected
        # CLV = $25 * 20 = $500
        clv = calc.calculate_clv_simple(100, 0.05)
        assert abs(clv - 500) < 10
        
        # Zero revenue -> zero CLV
        clv = calc.calculate_clv_simple(0, 0.05)
        assert clv == 0
        
        # Negative net margin -> zero CLV
        clv = calc.calculate_clv_simple(10, 0.05)  # $3 - $5 = -$2
        assert clv == 0
    
    def test_calculate_customer_clv(self, assumptions, sample_data):
        """Test per-customer CLV."""
        calc = CLVCalculator(assumptions)
        row = sample_data.iloc[0]
        
        clv = calc.calculate_customer_clv(row, row['predicted_churn_prob'], method='simple')
        assert clv >= 0
        
        clv_disc = calc.calculate_customer_clv(row, row['predicted_churn_prob'], method='discounted')
        assert clv_disc >= 0
        # Discounted should be lower or equal
        assert clv_disc <= clv * 1.1  # Allow small numerical differences
    
    def test_calculate_portfolio_clv(self, assumptions, sample_data):
        """Test portfolio CLV calculation."""
        calc = CLVCalculator(assumptions)
        
        churn_probs = sample_data['predicted_churn_prob'].values
        result = calc.calculate_portfolio_clv(sample_data, churn_probs)
        
        assert 'estimated_clv' in result.columns
        assert 'monthly_churn_hazard' in result.columns
        assert 'predicted_churn_prob' in result.columns
        assert len(result) == len(sample_data)
        assert (result['estimated_clv'] >= 0).all()
    
    def test_portfolio_summary(self, assumptions, sample_data):
        """Test portfolio summary statistics."""
        calc = CLVCalculator(assumptions)
        churn_probs = sample_data['predicted_churn_prob'].values
        
        clv_df = calc.calculate_portfolio_clv(sample_data, churn_probs)
        summary = calc.get_portfolio_summary(clv_df)
        
        assert 'total_estimated_clv' in summary
        assert 'mean_clv' in summary
        assert 'median_clv' in summary
        assert 'top_10_customers' in summary
        assert len(summary['top_10_customers']) <= 10
        assert summary['total_estimated_clv'] > 0
    
    def test_sensitivity_analysis(self, assumptions, sample_data):
        """Test sensitivity analysis."""
        calc = CLVCalculator(assumptions)
        churn_probs = sample_data['predicted_churn_prob'].values
        
        results = calc.sensitivity_analysis(
            sample_data, churn_probs,
            param_ranges={'gross_margin_pct': (0.1, 0.5)},
            n_steps=5
        )
        
        assert len(results) > 0
        assert 'parameter' in results.columns
        assert 'value' in results.columns
        assert 'total_clv' in results.columns
        assert (results['parameter'] == 'gross_margin_pct').all()
    
    def test_scenario_analysis(self, assumptions, sample_data):
        """Test scenario analysis."""
        calc = CLVCalculator(assumptions)
        churn_probs = sample_data['predicted_churn_prob'].values
        
        scenarios = {
            'low': {'gross_margin_pct': 0.15},
            'high': {'gross_margin_pct': 0.45}
        }
        
        results = calc.scenario_analysis(sample_data, churn_probs, scenarios)
        
        assert len(results) == 2
        assert 'scenario' in results.columns
        assert 'total_clv' in results.columns
        assert results[results['scenario'] == 'high']['total_clv'].values[0] > \
               results[results['scenario'] == 'low']['total_clv'].values[0]
    
    def test_convenience_function(self, sample_data):
        """Test calculate_clv_portfolio convenience function."""
        churn_probs = sample_data['predicted_churn_prob'].values
        
        clv_df, summary = calculate_clv_portfolio(sample_data, churn_probs)
        
        assert 'estimated_clv' in clv_df.columns
        assert 'total_estimated_clv' in summary
        assert summary['total_estimated_clv'] > 0
    
if __name__ == "__main__":
    pytest.main([__file__, "-v"])