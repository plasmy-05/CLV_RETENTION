"""
Unit tests for retention engine.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.retention_engine import (
    RetentionEngine, InterventionEconomics, run_retention_analysis
)
from src.customer_segmentation import RetentionSegmenter, segment_customers


class TestRetentionEngine:
    """Test retention engine functionality."""
    
    @pytest.fixture
    def sample_interventions(self):
        """Sample intervention configurations."""
        return {
            "discount_10": {
                "name": "10% Discount (12 months)",
                "cost_monthly": 0.10,
                "duration_months": 12,
                "success_probability": 0.30
            },
            "discount_20": {
                "name": "20% Discount (12 months)",
                "cost_monthly": 0.20,
                "duration_months": 12,
                "success_probability": 0.45
            },
            "loyalty_reward": {
                "name": "Loyalty Reward ($50)",
                "cost_monthly": 50.0 / 12,
                "duration_months": 12,
                "success_probability": 0.25
            },
            "no_intervention": {
                "name": "No Intervention",
                "cost_monthly": 0.0,
                "duration_months": 0,
                "success_probability": 0.0
            }
        }
    
    @pytest.fixture
    def sample_customer(self):
        """Sample customer data."""
        return pd.Series({
            'customerID': 'CUST_0001',
            'MonthlyCharges': 80.0,
            'tenure': 12,
            'Contract': 'Month-to-month',
            'PaymentMethod': 'Electronic check'
        })
    
    @pytest.fixture
    def sample_segmented_data(self):
        """Sample segmented customer data."""
        np.random.seed(42)
        n = 200
        
        data = {
            'customerID': [f'CUST_{i:04d}' for i in range(n)],
            'MonthlyCharges': np.random.uniform(20, 120, n).round(2),
            'tenure': np.random.randint(1, 72, n),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.25, 0.2]),
            'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n),
            'estimated_clv': np.random.uniform(100, 5000, n).round(2),
            'predicted_churn_prob': np.random.beta(2, 5, n),
            'value_risk_segment': np.random.choice(
                ['high_value_high_risk', 'high_value_low_risk', 'low_value_high_risk', 'low_value_low_risk'],
                n, p=[0.15, 0.35, 0.2, 0.3]
            )
        }
        
        return pd.DataFrame(data)
    
    def test_intervention_cost_percentage(self, sample_interventions, sample_customer):
        """Test percentage-based intervention cost."""
        engine = RetentionEngine(sample_interventions)
        
        # 10% discount on $80/month for 12 months
        cost = engine.calculate_intervention_cost('discount_10', 80.0)
        assert cost == 80.0 * 0.10 * 12  # $96
        
        # 20% discount
        cost = engine.calculate_intervention_cost('discount_20', 80.0)
        assert cost == 80.0 * 0.20 * 12  # $192
    
    def test_intervention_cost_fixed(self, sample_interventions, sample_customer):
        """Test fixed-cost intervention."""
        engine = RetentionEngine(sample_interventions)
        
        # $50 one-time, amortized over 12 months in config
        cost = engine.calculate_intervention_cost('loyalty_reward', 80.0)
        assert cost == (50.0 / 12) * 12  # $50
    
    def test_expected_benefit(self, sample_interventions):
        """Test expected benefit calculation."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        # 50% churn prob, $1000 CLV, 30% success rate
        benefit, recoverable = engine.calculate_expected_benefit(
            churn_prob=0.5, clv=1000, intervention_key='discount_10'
        )
        
        expected_recoverable = 1000 * 0.8  # $800
        expected_benefit = 0.5 * 800 * 0.3  # $120
        
        assert recoverable == expected_recoverable
        assert abs(benefit - expected_benefit) < 0.01
    
    def test_evaluate_customer_interventions(self, sample_interventions, sample_customer):
        """Test full intervention evaluation for a customer."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        evaluations = engine.evaluate_customer_interventions(
            sample_customer, churn_prob=0.6, clv=2000
        )
        
        assert len(evaluations) == len(sample_interventions)
        
        # Should be sorted by net benefit descending
        net_benefits = [e.expected_net_benefit for e in evaluations]
        assert net_benefits == sorted(net_benefits, reverse=True)
        
        # No intervention should have zero net benefit
        no_intv = [e for e in evaluations if e.intervention_name == 'No Intervention'][0]
        assert no_intv.expected_net_benefit == 0
        assert no_intv.recommended == False
    
    def test_get_best_intervention(self, sample_interventions, sample_customer):
        """Test best intervention selection."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        # High churn, high CLV -> discount_20 should win
        best = engine.get_best_intervention(sample_customer, churn_prob=0.7, clv=3000)
        assert best.recommended == True
        assert best.expected_net_benefit > 0
        
        # Low churn, low CLV -> no intervention
        best = engine.get_best_intervention(sample_customer, churn_prob=0.1, clv=200)
        assert best.intervention_name == 'No Intervention'
        assert best.recommended == False
    
    def test_generate_retention_plan(self, sample_interventions, sample_segmented_data):
        """Test full retention plan generation."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        plan = engine.generate_retention_plan(sample_segmented_data)
        
        assert 'recommended_intervention' in plan.columns
        assert 'expected_net_benefit' in plan.columns
        assert 'recommended' in plan.columns
        assert len(plan) == len(sample_segmented_data)
    
    def test_generate_action_report(self, sample_interventions, sample_segmented_data):
        """Test action report with budget constraint."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        plan = engine.generate_retention_plan(sample_segmented_data)
        action_report = engine.generate_action_report(plan, min_net_benefit=0, max_budget=5000)
        
        # Should only include recommended with positive net benefit
        assert (action_report['recommended'] == True).all()
        assert (action_report['expected_net_benefit'] >= 0).all()
        
        # Budget constraint
        if len(action_report) > 0:
            assert action_report['intervention_cost'].sum() <= 5000
    
    def test_calculate_portfolio_impact(self, sample_interventions, sample_segmented_data):
        """Test portfolio impact calculation."""
        engine = RetentionEngine(sample_interventions, recoverable_clv_pct=0.8)
        
        plan = engine.generate_retention_plan(sample_segmented_data)
        action_report = engine.generate_action_report(plan)
        impact = engine.calculate_portfolio_impact(action_report)
        
        assert 'total_intervention_cost' in impact
        assert 'total_expected_benefit' in impact
        assert 'total_net_benefit' in impact
        assert 'customers_targeted' in impact
        assert 'expected_churn_prevented' in impact
        assert 'roi' in impact
    
    def test_segmenter_assign_strategy(self, sample_segmented_data):
        """Test retention strategy assignment by segment."""
        segmenter = RetentionSegmenter()
        
        result = segmenter.assign_retention_strategy(sample_segmented_data)
        
        assert 'retention_strategy' in result.columns
        assert 'retention_priority' in result.columns
        assert 'recommended_interventions' in result.columns
        assert 'max_retention_cost_pct' in result.columns
        
        # Check priorities
        priorities = result.groupby('value_risk_segment')['retention_priority'].first()
        assert priorities['high_value_high_risk'] == 1
        assert priorities['high_value_low_risk'] == 2
        assert priorities['low_value_high_risk'] == 3
        assert priorities['low_value_low_risk'] == 4
    
    def test_run_retention_analysis(self, sample_segmented_data):
        """Test complete retention analysis pipeline."""
        full_plan, action_report, impact = run_retention_analysis(sample_segmented_data)
        
        assert len(full_plan) == len(sample_segmented_data)
        assert len(action_report) <= len(full_plan)
        assert 'total_net_benefit' in impact
    
    def test_playbook(self):
        """Test playbook retrieval."""
        segmenter = RetentionSegmenter()
        playbook = segmenter.get_playbook()
        
        assert 'high_value_high_risk' in playbook
        assert 'strategy' in playbook['high_value_high_risk']
        assert 'intervention_types' in playbook['high_value_high_risk']
        assert 'max_cost_pct_clv' in playbook['high_value_high_risk']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])