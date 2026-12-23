"""
Retention Recommendations Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any, List
import json


def render_retention_page(data: pd.DataFrame, segmented_data: pd.DataFrame = None):
    """Render the retention recommendations page."""
    
    st.title("🎯 Retention Recommendations")
    st.markdown("**Economically justified retention interventions for each customer**")
    
    # Intervention Configuration Sidebar
    with st.sidebar:
        st.subheader("Intervention Settings")
        
        # Default interventions
        default_interventions = {
            "discount_10": {
                "name": "10% Discount (12 months)",
                "cost_pct": 0.10,
                "duration": 12,
                "success_rate": 0.30,
                "cost_type": "percentage"
            },
            "discount_20": {
                "name": "20% Discount (12 months)",
                "cost_pct": 0.20,
                "duration": 12,
                "success_rate": 0.45,
                "cost_type": "percentage"
            },
            "loyalty_reward": {
                "name": "Loyalty Reward ($50)",
                "cost_pct": 50.0,
                "duration": 1,
                "success_rate": 0.25,
                "cost_type": "fixed"
            },
            "premium_support": {
                "name": "Premium Support ($15/mo)",
                "cost_pct": 15.0,
                "duration": 12,
                "success_rate": 0.35,
                "cost_type": "fixed_monthly"
            },
            "contract_upgrade": {
                "name": "Contract Upgrade Incentive",
                "cost_pct": -5.0,  # Negative = revenue increase
                "duration": 12,
                "success_rate": 0.40,
                "cost_type": "fixed_monthly"
            }
        }
        
        st.markdown("**Configure Interventions**")
        
        # Allow editing intervention parameters
        interventions = {}
        for key, intv in default_interventions.items():
            with st.expander(intv["name"]):
                if intv["cost_type"] == "percentage":
                    cost = st.slider(f"Discount %", 0, 50, int(intv["cost_pct"]*100), 5, key=f"cost_{key}") / 100
                elif intv["cost_type"] == "fixed":
                    cost = st.number_input(f"Cost ($)", 0, 500, int(intv["cost_pct"]), 10, key=f"cost_{key}")
                else:
                    cost = st.number_input(f"Monthly Cost ($)", -50, 100, int(intv["cost_pct"]), 5, key=f"cost_{key}")
                
                success = st.slider(f"Success Rate", 0.0, 1.0, intv["success_rate"], 0.05, key=f"success_{key}")
                duration = st.number_input(f"Duration (months)", 1, 24, intv["duration"], 1, key=f"duration_{key}")
                
                interventions[key] = {
                    "name": intv["name"],
                    "cost": cost,
                    "cost_type": intv["cost_type"],
                    "success_rate": success,
                    "duration": duration
                }
        
        # Economic parameters
        st.markdown("---")
        st.subheader("Economic Parameters")
        
        recoverable_pct = st.slider(
            "Recoverable CLV %", 50, 100, 80, 5
        ) / 100
        
        min_net_benefit = st.number_input(
            "Minimum Net Benefit ($)", -1000, 10000, 0, 100
        )
        
        budget_cap = st.number_input(
            "Monthly Budget Cap ($)", 0, 100000, 10000, 1000
        )
        
        # Segment-based strategy
        st.markdown("---")
        st.subheader("Segment Strategy")
        
        segment_strategies = {
            "high_value_high_risk": st.selectbox("High Value + High Risk", 
                ["Aggressive (20% discount)", "Premium Support", "Contract Upgrade"], index=0),
            "high_value_low_risk": st.selectbox("High Value + Low Risk",
                ["Loyalty Reward", "Service Improvement", "No Intervention"], index=0),
            "low_value_high_risk": st.selectbox("Low Value + High Risk",
                ["10% Discount", "No Intervention"], index=0),
            "low_value_low_risk": st.selectbox("Low Value + Low Risk",
                ["No Intervention"], index=0)
        }
    
    # Prepare data
    if segmented_data is None or 'value_risk_segment' not in segmented_data.columns:
        # Simple segmentation
        if 'estimated_clv' in data.columns and 'predicted_churn_prob' in data.columns:
            clv_thresh = data['estimated_clv'].median()
            risk_thresh = data['predicted_churn_prob'].quantile(0.7)
            segmented_data = segment_customers_simple(data, clv_thresh, risk_thresh)
        else:
            st.error("Need CLV and churn probability data for retention analysis")
            return
    
    # Calculate retention economics for each customer
    with st.spinner("Calculating retention economics..."):
        retention_plan = calculate_retention_economics(
            segmented_data, interventions, recoverable_pct
        )
    
    # Summary metrics
    st.subheader("Retention Portfolio Summary")
    
    # Filter recommended actions
    recommended = retention_plan[
        (retention_plan['recommended'] == True) & 
        (retention_plan['expected_net_benefit'] >= min_net_benefit)
    ].copy()
    
    # Apply budget constraint
    if budget_cap > 0:
        recommended = recommended.sort_values('expected_net_benefit', ascending=False)
        recommended['cumulative_cost'] = recommended['intervention_cost'].cumsum()
        recommended = recommended[recommended['cumulative_cost'] <= budget_cap]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Customers Analyzed", f"{len(retention_plan):,}")
    with col2:
        st.metric("Recommended Actions", f"{len(recommended):,}")
    with col3:
        total_cost = recommended['intervention_cost'].sum()
        st.metric("Total Intervention Cost", f"${total_cost:,.0f}")
    with col4:
        total_benefit = recommended['expected_retention_benefit'].sum()
        total_net = recommended['expected_net_benefit'].sum()
        st.metric("Total Net Benefit", f"${total_net:,.0f}", 
                 f"ROI: {total_net/total_cost*100:.0f}%" if total_cost > 0 else "N/A")
    
    # Intervention Distribution
    st.subheader("Recommended Interventions")
    
    if len(recommended) > 0:
        intv_dist = recommended['recommended_intervention'].value_counts().reset_index()
        intv_dist.columns = ['Intervention', 'Count']
        
        col_left, col_right = st.columns([2, 1])
        
        with col_left:
            fig = px.pie(intv_dist, values='Count', names='Intervention', 
                        title="Intervention Distribution", hole=0.4)
            fig.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col_right:
            # Cost vs Benefit
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=intv_dist['Intervention'],
                y=recommended.groupby('recommended_intervention')['intervention_cost'].sum().values,
                name='Cost', marker_color='red'
            ))
            fig.add_trace(go.Bar(
                x=intv_dist['Intervention'],
                y=recommended.groupby('recommended_intervention')['expected_retention_benefit'].sum().values,
                name='Expected Benefit', marker_color='green'
            ))
            fig.update_layout(title="Cost vs Benefit by Intervention", 
                            template="plotly_white", height=400, barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    
    # Action Plan Table
    st.subheader("Prioritized Action Plan")
    
    # Sort by priority and net benefit
    recommended = recommended.sort_values(
        ['retention_priority', 'expected_net_benefit'], 
        ascending=[True, False]
    )
    
    # Display columns
    display_cols = [
        'customerID', 'value_risk_segment', 'recommended_intervention',
        'intervention_cost', 'expected_retention_benefit', 'expected_net_benefit',
        'predicted_churn_prob', 'estimated_clv', 'success_probability', 'reason'
    ]
    display_cols = [c for c in display_cols if c in recommended.columns]
    
    # Format for display
    display_df = recommended[display_cols].copy()
    display_df['predicted_churn_prob'] = display_df['predicted_churn_prob'].apply(lambda x: f"{x:.1%}")
    display_df['intervention_cost'] = display_df['intervention_cost'].apply(lambda x: f"${x:,.0f}")
    display_df['expected_retention_benefit'] = display_df['expected_retention_benefit'].apply(lambda x: f"${x:,.0f}")
    display_df['expected_net_benefit'] = display_df['expected_net_benefit'].apply(lambda x: f"${x:,.0f}")
    display_df['success_probability'] = display_df['success_probability'].apply(lambda x: f"{x:.0%}")
    display_df['estimated_clv'] = display_df['estimated_clv'].apply(lambda x: f"${x:,.0f}")
    
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    
    # Detailed Customer View
    st.markdown("---")
    st.subheader("Customer Detail")
    
    if len(recommended) > 0:
        selected_customer = st.selectbox(
            "Select Customer for Details",
            recommended['customerID'].tolist(),
            format_func=lambda x: f"{x} (Net Benefit: ${recommended[recommended['customerID']==x]['expected_net_benefit'].values[0]:,.0f})"
        )
        
        if selected_customer:
            cust = recommended[recommended['customerID'] == selected_customer].iloc[0]
            render_customer_retention_detail(cust, interventions, retention_plan)
    
    # Download action plan
    csv = recommended.to_csv(index=False)
    st.download_button(
        "📥 Download Action Plan CSV",
        csv,
        "retention_action_plan.csv",
        "text/csv",
        use_container_width=True
    )
    
    # Playbook
    with st.expander("📖 Retention Playbook"):
        render_playbook(segment_strategies, interventions)


def segment_customers_simple(data: pd.DataFrame, clv_thresh: float, risk_thresh: float) -> pd.DataFrame:
    """Simple segmentation for retention page."""
    result = data.copy()
    high_value = result['estimated_clv'] >= clv_thresh
    high_risk = result['predicted_churn_prob'] >= risk_thresh
    
    conditions = [high_value & high_risk, high_value & ~high_risk, ~high_value & high_risk, ~high_value & ~high_risk]
    choices = ['high_value_high_risk', 'high_value_low_risk', 'low_value_high_risk', 'low_value_low_risk']
    result['value_risk_segment'] = np.select(conditions, choices)
    result['retention_priority'] = result['value_risk_segment'].map({
        'high_value_high_risk': 1, 'high_value_low_risk': 2,
        'low_value_high_risk': 3, 'low_value_low_risk': 4
    })
    return result


def calculate_retention_economics(
    data: pd.DataFrame, 
    interventions: Dict, 
    recoverable_pct: float
) -> pd.DataFrame:
    """Calculate retention economics for each customer."""
    results = []
    
    for _, row in data.iterrows():
        customer_id = row.get('customerID', 'Unknown')
        churn_prob = row.get('predicted_churn_prob', 0)
        clv = row.get('estimated_clv', 0)
        monthly_charges = row.get('MonthlyCharges', 0)
        segment = row.get('value_risk_segment', 'low_value_low_risk')
        priority = row.get('retention_priority', 4)
        
        if clv <= 0 or churn_prob <= 0:
            # No intervention for zero/negative CLV or zero risk
            best = {
                'customerID': customer_id,
                'value_risk_segment': segment,
                'retention_priority': priority,
                'recommended_intervention': 'No Intervention',
                'intervention_cost': 0,
                'churn_probability': churn_prob,
                'estimated_clv': clv,
                'recoverable_clv': 0,
                'success_probability': 0,
                'expected_retention_benefit': 0,
                'expected_net_benefit': 0,
                'recommended': False,
                'reason': 'CLV ≤ 0 or churn probability ≤ 0'
            }
            results.append(best)
            continue
        
        recoverable_clv = clv * recoverable_pct
        best_net_benefit = -np.inf
        best_intervention = None
        
        for int_key, intv in interventions.items():
            # Calculate cost
            if intv["cost_type"] == "percentage":
                total_cost = monthly_charges * intv["cost"] * intv["duration"]
            elif intv["cost_type"] == "fixed":
                total_cost = intv["cost"]
            else:  # fixed_monthly
                total_cost = intv["cost"] * intv["duration"]
            
            # Calculate benefit
            success_rate = intv["success_rate"]
            expected_benefit = churn_prob * recoverable_clv * success_rate
            net_benefit = expected_benefit - total_cost
            
            if net_benefit > best_net_benefit:
                best_net_benefit = net_benefit
                best_intervention = {
                    'name': intv["name"],
                    'cost': total_cost,
                    'success_rate': success_rate,
                    'expected_benefit': expected_benefit,
                    'net_benefit': net_benefit
                }
        
        recommended = best_net_benefit > 0
        reason = f"Net benefit: ${best_net_benefit:,.0f}" if recommended else f"Negative net benefit: ${best_net_benefit:,.0f}"
        
        results.append({
            'customerID': customer_id,
            'value_risk_segment': segment,
            'retention_priority': priority,
            'recommended_intervention': best_intervention['name'],
            'intervention_cost': best_intervention['cost'],
            'churn_probability': churn_prob,
            'estimated_clv': clv,
            'recoverable_clv': recoverable_clv,
            'success_probability': best_intervention['success_rate'],
            'expected_retention_benefit': best_intervention['expected_benefit'],
            'expected_net_benefit': best_intervention['net_benefit'],
            'recommended': recommended,
            'reason': reason
        })
    
    return pd.DataFrame(results)


def render_customer_retention_detail(customer: pd.Series, interventions: Dict, full_plan: pd.DataFrame):
    """Render detailed retention analysis for a customer."""
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Customer ID", customer['customerID'])
        st.metric("Segment", customer['value_risk_segment'].replace('_', ' ').title())
        st.metric("Priority", f"P{int(customer['retention_priority'])}")
    
    with col2:
        st.metric("Churn Probability", f"{customer['churn_probability']:.1%}")
        st.metric("Estimated CLV", f"${customer['estimated_clv']:,.0f}")
        st.metric("Recoverable CLV", f"${customer['recoverable_clv']:,.0f}")
    
    with col3:
        st.metric("Recommended", "✅ Yes" if customer['recommended'] else "❌ No")
        st.metric("Intervention", customer['recommended_intervention'])
        st.metric("Net Benefit", f"${customer['expected_net_benefit']:,.0f}")
    
    # Intervention comparison
    st.markdown("### All Intervention Options")
    
    churn_prob = customer['churn_probability']
    clv = customer['estimated_clv']
    monthly_charges = customer.get('MonthlyCharges', 0)
    recoverable_clv = clv * 0.8
    
    intv_comparison = []
    for int_key, intv in interventions.items():
        if intv["cost_type"] == "percentage":
            total_cost = monthly_charges * intv["cost"] * intv["duration"]
        elif intv["cost_type"] == "fixed":
            total_cost = intv["cost"]
        else:
            total_cost = intv["cost"] * intv["duration"]
        
        expected_benefit = churn_prob * recoverable_clv * intv["success_rate"]
        net_benefit = expected_benefit - total_cost
        
        intv_comparison.append({
            'Intervention': intv["name"],
            'Cost': total_cost,
            'Success Rate': intv["success_rate"],
            'Expected Benefit': expected_benefit,
            'Net Benefit': net_benefit,
            'Recommended': net_benefit > 0
        })
    
    intv_df = pd.DataFrame(intv_comparison)
    
    st.dataframe(
        intv_df.style.format({
            'Cost': '${:,.0f}',
            'Expected Benefit': '${:,.0f}',
            'Net Benefit': '${:,.0f}',
            'Success Rate': '{:.0%}'
        }).applymap(
            lambda x: 'background-color: #d4edda' if x == True else ('background-color: #f8d7da' if x == False else ''),
            subset=['Recommended']
        ),
        use_container_width=True,
        hide_index=True
    )
    
    # Visual comparison
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=intv_df['Intervention'], y=intv_df['Cost'],
        name='Cost', marker_color='red', opacity=0.7
    ))
    fig.add_trace(go.Bar(
        x=intv_df['Intervention'], y=intv_df['Expected Benefit'],
        name='Expected Benefit', marker_color='green', opacity=0.7
    ))
    fig.add_trace(go.Bar(
        x=intv_df['Intervention'], y=intv_df['Net Benefit'],
        name='Net Benefit', marker_color='blue', opacity=0.7
    ))
    fig.update_layout(title="Intervention Cost-Benefit Comparison", 
                     template="plotly_white", height=400, barmode='group')
    st.plotly_chart(fig, use_container_width=True)


def render_playbook(segment_strategies: Dict, interventions: Dict):
    """Render the retention playbook."""
    
    playbook = {
        "high_value_high_risk": {
            "title": "🔴 HIGH VALUE + HIGH CHURN RISK",
            "priority": "CRITICAL - Immediate Action Required",
            "strategy": "Personalized, high-touch retention with significant investment",
            "recommended_interventions": ["20% Discount", "Premium Support", "Contract Upgrade"],
            "max_investment": "Up to 20% of CLV",
            "rationale": "These customers represent the highest revenue at risk. Losing them has the largest financial impact. The cost of aggressive retention is justified by the high recoverable CLV.",
            "action_items": [
                "Assign dedicated retention specialist",
                "Offer 20% discount for 12 months",
                "Provide premium support access",
                "Incentivize annual contract upgrade",
                "Schedule executive check-in call",
                "Monitor weekly until stabilized"
            ]
        },
        "high_value_low_risk": {
            "title": "🟢 HIGH VALUE + LOW CHURN RISK",
            "priority": "HIGH - Proactive Relationship Management",
            "strategy": "Deepen relationship and increase loyalty",
            "recommended_interventions": ["Loyalty Reward", "Service Improvement", "Exclusive Access"],
            "max_investment": "Up to 5% of CLV",
            "rationale": "These are your most valuable loyal customers. Small investments in relationship building yield high returns through increased loyalty, referrals, and expansion revenue.",
            "action_items": [
                "Send personalized loyalty reward",
                "Offer exclusive beta access to new features",
                "Invite to customer advisory board",
                "Provide proactive service reviews",
                "Recognize tenure milestones"
            ]
        },
        "low_value_high_risk": {
            "title": "🟡 LOW VALUE + HIGH CHURN RISK",
            "priority": "MEDIUM - Automated, Low-Cost Interventions",
            "strategy": "Cost-effective automated retention",
            "recommended_interventions": ["10% Discount", "Targeted Email Campaign"],
            "max_investment": "Up to 10% of CLV",
            "rationale": "These customers are at risk but have low lifetime value. Only low-cost, scalable interventions are economically justified. Avoid high-touch expensive outreach.",
            "action_items": [
                "Trigger automated retention email sequence",
                "Offer 10% discount via self-service portal",
                "Highlight unused features/value",
                "Monitor for engagement signals",
                "Escalate only if high-value signals appear"
            ]
        },
        "low_value_low_risk": {
            "title": "🔵 LOW VALUE + LOW CHURN RISK",
            "priority": "LOW - Standard Engagement",
            "strategy": "Maintain baseline engagement, no special retention spend",
            "recommended_interventions": ["Standard Communications", "Self-Service Resources"],
            "max_investment": "$0 (no special retention budget)",
            "rationale": "These customers are neither high-value nor at immediate risk. Standard marketing and product communications are sufficient. Retention spend would not be economically justified.",
            "action_items": [
                "Include in regular newsletter",
                "Provide self-service knowledge base",
                "Standard product updates",
                "Monitor for segment migration"
            ]
        }
    }
    
    for segment_key, details in playbook.items():
        with st.expander(details["title"]):
            st.markdown(f"**Priority:** {details['priority']}")
            st.markdown(f"**Strategy:** {details['strategy']}")
            st.markdown(f"**Max Investment:** {details['max_investment']}")
            st.markdown(f"**Rationale:** {details['rationale']}")
            
            st.markdown("**Recommended Interventions:**")
            for intv in details['recommended_interventions']:
                st.markdown(f"- {intv}")
            
            st.markdown("**Action Items:**")
            for item in details['action_items']:
                st.markdown(f"- {item}")


if __name__ == "__main__":
    st.write("Retention page module - import in main app")