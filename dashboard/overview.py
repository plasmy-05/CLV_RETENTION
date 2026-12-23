"""
Executive Overview Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, Any, Optional


def render_overview_page(data: pd.DataFrame, predictions: pd.DataFrame = None, clv_data: pd.DataFrame = None):
    """Render the executive overview page."""
    
    st.title("📊 Executive Overview")
    st.markdown("**Key Business Metrics at a Glance**")
    
    # Calculate KPIs
    total_customers = len(data)
    
    # Churn rate
    if 'Churn' in data.columns:
        actual_churn_rate = data['Churn'].mean() * 100
    else:
        actual_churn_rate = 0
    
    # Predicted high-risk customers
    if predictions is not None and 'predicted_churn_prob' in predictions.columns:
        high_risk_count = (predictions['predicted_churn_prob'] >= 0.5).sum()
        avg_churn_prob = predictions['predicted_churn_prob'].mean() * 100
    else:
        high_risk_count = 0
        avg_churn_prob = 0
    
    # CLV metrics
    if clv_data is not None and 'estimated_clv' in clv_data.columns:
        avg_clv = clv_data['estimated_clv'].mean()
        total_portfolio_clv = clv_data['estimated_clv'].sum()
        high_value_at_risk = clv_data[
            (clv_data['estimated_clv'] > clv_data['estimated_clv'].median()) & 
            (clv_data.get('predicted_churn_prob', 0) > 0.5)
        ] if 'predicted_churn_prob' in clv_data.columns else pd.DataFrame()
        high_value_at_risk_count = len(high_value_at_risk)
    else:
        avg_clv = 0
        total_portfolio_clv = 0
        high_value_at_risk_count = 0
    
    # KPI Cards Row 1
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}",
            help="Total customers in dataset"
        )
    
    with col2:
        st.metric(
            "Actual Churn Rate",
            f"{actual_churn_rate:.1f}%",
            delta=f"{actual_churn_rate - 20:.1f}% vs 20% benchmark",
            delta_color="inverse",
            help="Historical churn rate"
        )
    
    with col3:
        st.metric(
            "Predicted High-Risk",
            f"{high_risk_count:,}",
            f"{high_risk_count/total_customers*100:.1f}% of base",
            help="Customers with >50% predicted churn probability"
        )
    
    with col4:
        st.metric(
            "Avg Churn Probability",
            f"{avg_churn_prob:.1f}%",
            help="Mean predicted churn probability"
        )
    
    # KPI Cards Row 2
    col5, col6, col7, col8 = st.columns(4)
    
    with col5:
        st.metric(
            "Avg Estimated CLV",
            f"${avg_clv:,.0f}",
            help="Average customer lifetime value"
        )
    
    with col6:
        st.metric(
            "Total Portfolio CLV",
            f"${total_portfolio_clv:,.0f}",
            help="Sum of all estimated CLVs"
        )
    
    with col7:
        st.metric(
            "High-Value at Risk",
            f"{high_value_at_risk_count:,}",
            help="High CLV customers with high churn risk"
        )
    
    with col8:
        # Retention opportunity
        if clv_data is not None and 'predicted_churn_prob' in clv_data.columns:
            at_risk_clv = clv_data[clv_data['predicted_churn_prob'] > 0.5]['estimated_clv'].sum()
            st.metric(
                "CLV at Risk",
                f"${at_risk_clv:,.0f}",
                help="Estimated CLV of customers likely to churn"
            )
        else:
            st.metric("CLV at Risk", "N/A")
    
    st.markdown("---")
    
    # Charts Row 1
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Customer Churn Distribution")
        if 'Churn' in data.columns:
            churn_counts = data['Churn'].value_counts()
            fig = go.Figure(go.Bar(
                x=['Retained', 'Churned'],
                y=[churn_counts.get(0, 0), churn_counts.get(1, 0)],
                marker_color=['#2ca02c', '#d62728'],
                text=[f"{churn_counts.get(0, 0):,}", f"{churn_counts.get(1, 0):,}"],
                textposition='auto'
            ))
            fig.update_layout(
                template="plotly_white",
                yaxis_title="Number of Customers",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("Churn Probability Distribution")
        if predictions is not None and 'predicted_churn_prob' in predictions.columns:
            fig = px.histogram(
                predictions, x='predicted_churn_prob',
                nbins=30, title="Predicted Churn Probabilities",
                labels={'predicted_churn_prob': 'Churn Probability', 'count': 'Customers'}
            )
            fig.update_layout(template="plotly_white", height=350)
            fig.add_vline(x=0.5, line_dash="dash", line_color="red", annotation_text="Default Threshold")
            st.plotly_chart(fig, use_container_width=True)
    
    # Charts Row 2
    col_left2, col_right2 = st.columns(2)
    
    with col_left2:
        st.subheader("Churn Rate by Contract Type")
        if 'Contract' in data.columns and 'Churn' in data.columns:
            contract_churn = data.groupby('Contract')['Churn'].mean().reset_index()
            contract_churn['Churn'] *= 100
            fig = px.bar(
                contract_churn, x='Contract', y='Churn',
                color='Contract', color_discrete_sequence=px.colors.qualitative.Set2,
                labels={'Churn': 'Churn Rate (%)'}
            )
            fig.update_layout(template="plotly_white", height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    with col_right2:
        st.subheader("CLV Distribution")
        if clv_data is not None and 'estimated_clv' in clv_data.columns:
            fig = px.histogram(
                clv_data, x='estimated_clv',
                nbins=30, title="Estimated Customer Lifetime Value",
                labels={'estimated_clv': 'CLV ($)', 'count': 'Customers'}
            )
            fig.update_layout(template="plotly_white", height=350)
            fig.add_vline(x=clv_data['estimated_clv'].median(), line_dash="dash", 
                         line_color="blue", annotation_text="Median")
            st.plotly_chart(fig, use_container_width=True)
    
    # Key Insights
    st.markdown("---")
    st.subheader("🔍 Key Business Insights")
    
    insights = []
    
    if 'Contract' in data.columns and 'Churn' in data.columns:
        monthly_churn = data[data['Contract'] == 'Month-to-month']['Churn'].mean() * 100
        yearly_churn = data[data['Contract'] == 'One year']['Churn'].mean() * 100
        insights.append(f"**Contract Risk**: Month-to-month customers churn at {monthly_churn:.1f}% vs {yearly_churn:.1f}% for annual contracts.")
    
    if 'PaymentMethod' in data.columns and 'Churn' in data.columns:
        ec_churn = data[data['PaymentMethod'] == 'Electronic check']['Churn'].mean() * 100
        auto_churn = data[data['PaymentMethod'].isin(['Bank transfer (automatic)', 'Credit card (automatic)'])]['Churn'].mean() * 100
        insights.append(f"**Payment Risk**: Electronic check users churn at {ec_churn:.1f}% vs {auto_churn:.1f}% for auto-pay.")
    
    if predictions is not None and 'predicted_churn_prob' in predictions.columns:
        high_risk_pct = (predictions['predicted_churn_prob'] > 0.7).mean() * 100
        insights.append(f"**High Risk Segment**: {high_risk_pct:.1f}% of customers have >70% churn probability.")
    
    if clv_data is not None:
        insights.append(f"**Portfolio Value**: Total estimated CLV of ${total_portfolio_clv:,.0f} with ${at_risk_clv:,.0f} at risk.")
    
    for insight in insights:
        st.markdown(f"- {insight}")
    
    # Quick Actions
    st.markdown("---")
    st.subheader("⚡ Quick Actions")
    
    action_cols = st.columns(4)
    with action_cols[0]:
        if st.button("📥 View High-Risk Customers", use_container_width=True):
            st.session_state.page = "Churn Prediction"
            st.rerun()
    with action_cols[1]:
        if st.button("💰 Analyze CLV Segments", use_container_width=True):
            st.session_state.page = "Customer Segmentation"
            st.rerun()
    with action_cols[2]:
        if st.button("🎯 Generate Retention Plan", use_container_width=True):
            st.session_state.page = "Retention Recommendations"
            st.rerun()
    with action_cols[3]:
        if st.button("📊 Model Performance", use_container_width=True):
            st.session_state.page = "Model Performance"
            st.rerun()


if __name__ == "__main__":
    st.write("Overview page module - import in main app")