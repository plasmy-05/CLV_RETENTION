"""
CLV Analytics Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any


def render_clv_page(data: pd.DataFrame, clv_data: pd.DataFrame = None, assumptions: Dict = None):
    """Render the CLV analytics page."""
    
    st.title("💰 Customer Lifetime Value Analytics")
    st.markdown("**Estimate and analyze customer lifetime value with configurable assumptions**")
    
    # CLV Assumptions Sidebar
    with st.sidebar:
        st.subheader("CLV Assumptions")
        
        # Default assumptions
        default_assumptions = {
            'gross_margin_pct': 0.30,
            'discount_rate_annual': 0.10,
            'servicing_cost_monthly': 5.0,
            'time_horizon_months': 24,
            'recoverable_clv_pct': 0.80
        }
        
        if assumptions:
            default_assumptions.update(assumptions)
        
        gross_margin = st.slider(
            "Gross Margin (%)", 10, 50, int(default_assumptions['gross_margin_pct']*100), 5
        ) / 100
        
        discount_rate = st.slider(
            "Annual Discount Rate (%)", 5, 20, int(default_assumptions['discount_rate_annual']*100), 1
        ) / 100
        
        servicing_cost = st.number_input(
            "Monthly Servicing Cost ($)", 0.0, 50.0, default_assumptions['servicing_cost_monthly'], 1.0
        )
        
        time_horizon = st.slider(
            "Time Horizon (months)", 12, 60, default_assumptions['time_horizon_months'], 6
        )
        
        recoverable_pct = st.slider(
            "Recoverable CLV (%)", 50, 100, int(default_assumptions['recoverable_clv_pct']*100), 5
        ) / 100
        
        current_assumptions = {
            'gross_margin_pct': gross_margin,
            'discount_rate_annual': discount_rate,
            'servicing_cost_monthly': servicing_cost,
            'time_horizon_months': time_horizon,
            'recoverable_clv_pct': recoverable_pct
        }
    
    # Calculate CLV if not provided
    if clv_data is None or 'estimated_clv' not in clv_data.columns:
        st.info("Calculating CLV with current assumptions...")
        clv_data = calculate_clv_simple(data, current_assumptions)
    
    # Summary metrics
    st.subheader("Portfolio CLV Summary")
    
    total_clv = clv_data['estimated_clv'].sum()
    avg_clv = clv_data['estimated_clv'].mean()
    median_clv = clv_data['estimated_clv'].median()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Portfolio CLV", f"${total_clv:,.0f}")
    with col2:
        st.metric("Average CLV", f"${avg_clv:,.0f}")
    with col3:
        st.metric("Median CLV", f"${median_clv:,.0f}")
    with col4:
        # CLV at risk
        if 'predicted_churn_prob' in clv_data.columns:
            at_risk = clv_data[clv_data['predicted_churn_prob'] > 0.5]['estimated_clv'].sum()
            st.metric("CLV at Risk (>50% churn)", f"${at_risk:,.0f}")
        else:
            st.metric("CLV at Risk", "N/A")
    
    # CLV Distribution
    st.subheader("CLV Distribution")
    
    col_left, col_right = st.columns(2)
    
    with col_left:
        fig = px.histogram(
            clv_data, x='estimated_clv', nbins=40,
            labels={'estimated_clv': 'CLV ($)', 'count': 'Customers'}
        )
        fig.add_vline(x=median_clv, line_dash="dash", line_color="blue", 
                     annotation_text=f"Median: ${median_clv:,.0f}")
        fig.add_vline(x=avg_clv, line_dash="dash", line_color="red", 
                     annotation_text=f"Mean: ${avg_clv:,.0f}")
        fig.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        # Box plot by churn status
        if 'actual_churn' in clv_data.columns or 'Churn' in clv_data.columns:
            churn_col = 'actual_churn' if 'actual_churn' in clv_data.columns else 'Churn'
            fig = go.Figure()
            for val, name, color in [(0, 'Retained', '#2ca02c'), (1, 'Churned', '#d62728')]:
                subset = clv_data[clv_data[churn_col] == val]['estimated_clv']
                fig.add_trace(go.Box(y=subset, name=name, marker_color=color, boxpoints='outliers'))
            fig.update_layout(title="CLV by Actual Churn Status", template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            # Box plot by predicted risk
            if 'predicted_churn_prob' in clv_data.columns:
                clv_data = clv_data.copy()
                clv_data['risk_group'] = pd.cut(
                    clv_data['predicted_churn_prob'],
                    bins=[0, 0.3, 0.5, 0.7, 1.0],
                    labels=['Low', 'Medium', 'High', 'Very High']
                )
                fig = px.box(clv_data, x='risk_group', y='estimated_clv',
                           color='risk_group', title="CLV by Predicted Risk")
                fig.update_layout(template="plotly_white", height=400)
                st.plotly_chart(fig, use_container_width=True)
    
    # CLV vs Churn Probability Scatter
    st.subheader("CLV vs Churn Risk")
    
    if 'predicted_churn_prob' in clv_data.columns:
        fig = px.scatter(
            clv_data, x='predicted_churn_prob', y='estimated_clv',
            color='MonthlyCharges' if 'MonthlyCharges' in clv_data.columns else None,
            size='tenure' if 'tenure' in clv_data.columns else None,
            hover_data=['customerID', 'MonthlyCharges', 'tenure', 'Contract'] 
                     if all(c in clv_data.columns for c in ['customerID', 'MonthlyCharges', 'tenure', 'Contract']) else ['customerID'],
            labels={'predicted_churn_prob': 'Predicted Churn Probability', 'estimated_clv': 'Estimated CLV ($)'},
            title="Customer Value vs Churn Risk"
        )
        fig.add_hline(y=median_clv, line_dash="dash", line_color="blue", annotation_text="Median CLV")
        fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    # Top Customers by CLV
    st.subheader("Top 20 Customers by CLV")
    
    top_customers = clv_data.nlargest(20, 'estimated_clv')[
        ['customerID', 'estimated_clv', 'MonthlyCharges', 'tenure', 'Contract', 
         'predicted_churn_prob', 'risk_category'] if 'risk_category' in clv_data.columns 
         else ['customerID', 'estimated_clv', 'MonthlyCharges', 'tenure', 'Contract', 'predicted_churn_prob']
    ].copy()
    
    st.dataframe(
        top_customers.style.format({
            'estimated_clv': '${:,.0f}',
            'MonthlyCharges': '${:.2f}',
            'predicted_churn_prob': '{:.1%}'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Sensitivity Analysis
    st.markdown("---")
    st.subheader("📊 Sensitivity Analysis")
    st.markdown("How do CLV estimates change with different assumptions?")
    
    # Run sensitivity analysis
    if st.button("Run Sensitivity Analysis", use_container_width=True):
        with st.spinner("Running sensitivity analysis..."):
            sensitivity_results = run_sensitivity_analysis(data, current_assumptions)
            
            # Plot results
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=list(sensitivity_results['parameter'].unique())
            )
            
            for idx, param in enumerate(sensitivity_results['parameter'].unique()):
                row = idx // 2 + 1
                col = idx % 2 + 1
                param_data = sensitivity_results[sensitivity_results['parameter'] == param]
                
                fig.add_trace(go.Scatter(
                    x=param_data['value'], y=param_data['total_clv'],
                    mode='lines+markers', name=param,
                    line=dict(width=3)
                ), row=row, col=col)
            
            fig.update_layout(height=600, template="plotly_white", showlegend=False)
            fig.update_xaxes(title_text="Parameter Value")
            fig.update_yaxes(title_text="Total Portfolio CLV ($)")
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show data
            with st.expander("View Sensitivity Data"):
                st.dataframe(sensitivity_results, use_container_width=True)
    
    # Scenario Comparison
    st.markdown("---")
    st.subheader("🎭 Scenario Comparison")
    
    scenarios = {
        'Conservative': {
            'gross_margin_pct': 0.20,
            'discount_rate_annual': 0.15,
            'servicing_cost_monthly': 10,
            'time_horizon_months': 12
        },
        'Base Case': current_assumptions,
        'Optimistic': {
            'gross_margin_pct': 0.40,
            'discount_rate_annual': 0.05,
            'servicing_cost_monthly': 2,
            'time_horizon_months': 36
        }
    }
    
    scenario_results = []
    for name, params in scenarios.items():
        clv_scenario = calculate_clv_simple(data, params)
        total = clv_scenario['estimated_clv'].sum()
        avg = clv_scenario['estimated_clv'].mean()
        scenario_results.append({
            'Scenario': name,
            'Total CLV': total,
            'Avg CLV': avg,
            **params
        })
    
    scenario_df = pd.DataFrame(scenario_results)
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.dataframe(
            scenario_df[['Scenario', 'Total CLV', 'Avg CLV']].style.format({
                'Total CLV': '${:,.0f}',
                'Avg CLV': '${:,.0f}'
            }),
            use_container_width=True,
            hide_index=True
        )
    
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=scenario_df['Scenario'], y=scenario_df['Total CLV'],
            text=scenario_df['Total CLV'].apply(lambda x: f'${x:,.0f}'),
            textposition='auto', marker_color=['red', 'blue', 'green']
        ))
        fig.update_layout(title="Total Portfolio CLV by Scenario", template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # CLV Formula Explanation
    with st.expander("📐 CLV Calculation Methodology"):
        st.markdown("""
        **Contribution-Based CLV Formula:**
        
        ```
        CLV = Monthly Net Margin × Expected Customer Lifetime
        
        Monthly Net Margin = MonthlyCharges × Gross Margin % - Servicing Cost
        
        Expected Lifetime = 1 / Monthly Churn Hazard (geometric survival)
        ```
        
        **Monthly Churn Hazard Calculation:**
        - For customer with tenure T and predicted churn probability p:
        - p = 1 - (1 - h)^T → h = 1 - (1 - p)^(1/T)
        - For new customers (T=0): use population average (~3%/month)
        
        **Discounted CLV (Optional):**
        - Apply monthly discount rate: r = (1 + annual_rate)^(1/12) - 1
        - Sum discounted future margins over time horizon
        
        **Key Assumptions:**
        - Gross margin applies to monthly revenue
        - Servicing costs are constant per month
        - Churn hazard is constant over time
        - Recoverable CLV = 80% of estimated CLV (some costs are sunk)
        """)


def calculate_clv_simple(data: pd.DataFrame, assumptions: Dict) -> pd.DataFrame:
    """Simple CLV calculation for dashboard."""
    df = data.copy()
    
    # Ensure required columns
    if 'MonthlyCharges' not in df.columns:
        df['MonthlyCharges'] = 0
    if 'tenure' not in df.columns:
        df['tenure'] = 0
    if 'predicted_churn_prob' not in df.columns:
        df['predicted_churn_prob'] = 0.3
    
    # Monthly net margin
    monthly_margin = df['MonthlyCharges'] * assumptions['gross_margin_pct']
    monthly_net = monthly_margin - assumptions['servicing_cost_monthly']
    monthly_net = monthly_net.clip(lower=0)  # No negative margins
    
    # Monthly churn hazard
    def calc_hazard(row):
        churn_prob = row['predicted_churn_prob']
        tenure = row['tenure']
        if tenure <= 0:
            return 0.03  # Default 3% monthly
        p = np.clip(churn_prob, 0.001, 0.999)
        return float(np.clip(1 - (1 - p) ** (1 / tenure), 0.001, 0.5))
    
    df['monthly_churn_hazard'] = df.apply(calc_hazard, axis=1)
    
    # Expected lifetime (months)
    df['expected_lifetime_months'] = 1 / df['monthly_churn_hazard']
    df['expected_lifetime_months'] = df['expected_lifetime_months'].clip(
        upper=assumptions['time_horizon_months']
    )
    
    # CLV
    df['estimated_clv'] = monthly_net * df['expected_lifetime_months']
    
    return df


def run_sensitivity_analysis(data: pd.DataFrame, base_assumptions: Dict) -> pd.DataFrame:
    """Run sensitivity analysis on key parameters."""
    param_ranges = {
        'gross_margin_pct': np.linspace(0.10, 0.50, 9),
        'discount_rate_annual': np.linspace(0.05, 0.20, 9),
        'time_horizon_months': np.linspace(12, 60, 9).astype(int),
        'servicing_cost_monthly': np.linspace(0, 20, 9)
    }
    
    results = []
    
    for param, values in param_ranges.items():
        for val in values:
            test_assumptions = {**base_assumptions, param: val}
            clv_df = calculate_clv_simple(data, test_assumptions)
            total_clv = clv_df['estimated_clv'].sum()
            results.append({
                'parameter': param,
                'value': val,
                'total_clv': total_clv,
                'mean_clv': clv_df['estimated_clv'].mean()
            })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    st.write("CLV page module - import in main app")