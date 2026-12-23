"""
Customer Segmentation Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any


def render_segmentation_page(data: pd.DataFrame, segmented_data: pd.DataFrame = None):
    """Render the customer segmentation page."""
    
    st.title("👥 Customer Value-Risk Segmentation")
    st.markdown("**Segment customers by CLV (value) and churn probability (risk)**")
    
    # Segmentation controls
    with st.sidebar:
        st.subheader("Segmentation Thresholds")
        
        # CLV threshold method
        clv_method = st.radio(
            "CLV Threshold Method",
            ["Median", "Percentile", "Absolute"],
            help="How to define high vs low value"
        )
        
        if clv_method == "Percentile":
            clv_percentile = st.slider("CLV Percentile", 10, 90, 50, 5)
            clv_threshold = np.percentile(data['estimated_clv'], clv_percentile) if 'estimated_clv' in data.columns else 1000
        elif clv_method == "Absolute":
            clv_threshold = st.number_input("CLV Threshold ($)", 0, 10000, 1000, 100)
        else:
            clv_threshold = np.median(data['estimated_clv']) if 'estimated_clv' in data.columns else 1000
        
        # Churn risk threshold method
        risk_method = st.radio(
            "Churn Risk Threshold Method",
            ["Percentile", "Absolute"],
            help="How to define high vs low risk"
        )
        
        if risk_method == "Percentile":
            risk_percentile = st.slider("Risk Percentile", 50, 95, 70, 5)
            risk_threshold = np.percentile(data['predicted_churn_prob'], risk_percentile) if 'predicted_churn_prob' in data.columns else 0.5
        else:
            risk_threshold = st.slider("Risk Threshold", 0.0, 1.0, 0.5, 0.05)
        
        st.markdown(f"**Current Thresholds:**")
        st.markdown(f"- CLV: ${clv_threshold:,.0f}")
        st.markdown(f"- Churn Risk: {risk_threshold:.1%}")
    
    # Perform segmentation if not provided
    if segmented_data is None or 'value_risk_segment' not in segmented_data.columns:
        segmented_data = segment_customers(data, clv_threshold, risk_threshold)
    
    # Segment summary
    st.subheader("Segment Overview")
    
    segment_order = [
        'high_value_high_risk',
        'high_value_low_risk', 
        'low_value_high_risk',
        'low_value_low_risk'
    ]
    
    segment_labels = {
        'high_value_high_risk': '🔴 HIGH VALUE + HIGH RISK',
        'high_value_low_risk': '🟢 HIGH VALUE + LOW RISK',
        'low_value_high_risk': '🟡 LOW VALUE + HIGH RISK',
        'low_value_low_risk': '🔵 LOW VALUE + LOW RISK'
    }
    
    segment_colors = {
        'high_value_high_risk': '#d62728',
        'high_value_low_risk': '#2ca02c',
        'low_value_high_risk': '#ff7f0e',
        'low_value_low_risk': '#1f77b4'
    }
    
    # Summary cards
    cols = st.columns(4)
    
    for idx, segment in enumerate(segment_order):
        subset = segmented_data[segmented_data['value_risk_segment'] == segment]
        count = len(subset)
        pct = count / len(segmented_data) * 100
        
        with cols[idx]:
            avg_clv = subset['estimated_clv'].mean() if 'estimated_clv' in subset.columns else 0
            avg_risk = subset['predicted_churn_prob'].mean() if 'predicted_churn_prob' in subset.columns else 0
            
            st.metric(
                segment_labels[segment],
                f"{count:,} ({pct:.1f}%)",
                f"Avg CLV: ${avg_clv:,.0f} | Risk: {avg_risk:.1%}"
            )
    
    # Value-Risk Scatter Plot
    st.subheader("Value-Risk Matrix")
    
    if 'estimated_clv' in segmented_data.columns and 'predicted_churn_prob' in segmented_data.columns:
        fig = px.scatter(
            segmented_data,
            x='predicted_churn_prob',
            y='estimated_clv',
            color='value_risk_segment',
            color_discrete_map=segment_colors,
            hover_data=['customerID', 'MonthlyCharges', 'tenure', 'Contract', 'PaymentMethod']
                   if all(c in segmented_data.columns for c in ['customerID', 'MonthlyCharges', 'tenure', 'Contract', 'PaymentMethod']) else ['customerID'],
            labels={
                'predicted_churn_prob': 'Predicted Churn Probability',
                'estimated_clv': 'Estimated CLV ($)',
                'value_risk_segment': 'Segment'
            },
            title="Customer Segments: Value vs Risk"
        )
        
        # Add threshold lines
        fig.add_hline(y=clv_threshold, line_dash="dash", line_color="gray", 
                     annotation_text=f"CLV Threshold: ${clv_threshold:,.0f}")
        fig.add_vline(x=risk_threshold, line_dash="dash", line_color="gray", 
                     annotation_text=f"Risk Threshold: {risk_threshold:.0%}")
        
        # Add quadrant labels
        max_clv = segmented_data['estimated_clv'].max()
        max_risk = segmented_data['predicted_churn_prob'].max()
        
        fig.add_annotation(x=0.85, y=max_clv*0.9, text="HIGH VALUE<br>HIGH RISK",
                          showarrow=False, font=dict(color="#d62728", size=12))
        fig.add_annotation(x=0.15, y=max_clv*0.9, text="HIGH VALUE<br>LOW RISK",
                          showarrow=False, font=dict(color="#2ca02c", size=12))
        fig.add_annotation(x=0.85, y=max_clv*0.1, text="LOW VALUE<br>HIGH RISK",
                          showarrow=False, font=dict(color="#ff7f0e", size=12))
        fig.add_annotation(x=0.15, y=max_clv*0.1, text="LOW VALUE<br>LOW RISK",
                          showarrow=False, font=dict(color="#1f77b4", size=12))
        
        fig.update_layout(template="plotly_white", height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    # Segment Details Tabs
    st.subheader("Segment Details")
    
    tabs = st.tabs([segment_labels[s] for s in segment_order])
    
    for tab, segment in zip(tabs, segment_order):
        with tab:
            render_segment_detail(segmented_data, segment, segment_labels[segment])
    
    # Segment Comparison
    st.markdown("---")
    st.subheader("Segment Comparison")
    
    comparison_data = []
    for segment in segment_order:
        subset = segmented_data[segmented_data['value_risk_segment'] == segment]
        if len(subset) == 0:
            continue
        
        comparison_data.append({
            'Segment': segment_labels[segment],
            'Count': len(subset),
            'Percentage': len(subset) / len(segmented_data) * 100,
            'Avg CLV': subset['estimated_clv'].mean() if 'estimated_clv' in subset.columns else 0,
            'Median CLV': subset['estimated_clv'].median() if 'estimated_clv' in subset.columns else 0,
            'Total CLV': subset['estimated_clv'].sum() if 'estimated_clv' in subset.columns else 0,
            'Avg Churn Prob': subset['predicted_churn_prob'].mean() if 'predicted_churn_prob' in subset.columns else 0,
            'Avg Monthly Charges': subset['MonthlyCharges'].mean() if 'MonthlyCharges' in subset.columns else 0,
            'Avg Tenure': subset['tenure'].mean() if 'tenure' in subset.columns else 0
        })
    
    comp_df = pd.DataFrame(comparison_data)
    
    # Bar chart comparison
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=['Avg CLV', 'Avg Churn Probability', 'Avg Monthly Charges', 'Avg Tenure']
    )
    
    for idx, col in enumerate(['Avg CLV', 'Avg Churn Prob', 'Avg Monthly Charges', 'Avg Tenure']):
        row = idx // 2 + 1
        col_idx = idx % 2 + 1
        fig.add_trace(go.Bar(
            x=comp_df['Segment'], y=comp_df[col],
            marker_color=[segment_colors[s] for s in segment_order],
            text=comp_df[col].round(1).astype(str),
            textposition='auto',
            name=col
        ), row=row, col=col_idx)
    
    fig.update_layout(template="plotly_white", height=600, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Download segmented data
    csv = segmented_data.to_csv(index=False)
    st.download_button(
        "📥 Download Segmented Data",
        csv,
        "customer_segments.csv",
        "text/csv",
        use_container_width=True
    )


def segment_customers(data: pd.DataFrame, clv_threshold: float, risk_threshold: float) -> pd.DataFrame:
    """Segment customers based on thresholds."""
    result = data.copy()
    
    if 'estimated_clv' not in result.columns:
        result['estimated_clv'] = 1000  # Default
    if 'predicted_churn_prob' not in result.columns:
        result['predicted_churn_prob'] = 0.3  # Default
    
    high_value = result['estimated_clv'] >= clv_threshold
    high_risk = result['predicted_churn_prob'] >= risk_threshold
    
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
    result['clv_threshold'] = clv_threshold
    result['risk_threshold'] = risk_threshold
    
    return result


def render_segment_detail(data: pd.DataFrame, segment: str, label: str):
    """Render detailed view for a segment."""
    subset = data[data['value_risk_segment'] == segment]
    
    if len(subset) == 0:
        st.info("No customers in this segment")
        return
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"### {label}")
        st.markdown(f"**{len(subset):,} customers** ({len(subset)/len(data)*100:.1f}% of base)")
        
        # Key metrics
        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Avg CLV", f"${subset['estimated_clv'].mean():,.0f}" if 'estimated_clv' in subset.columns else "N/A")
        with metric_cols[1]:
            st.metric("Avg Churn Risk", f"{subset['predicted_churn_prob'].mean():.1%}" if 'predicted_churn_prob' in subset.columns else "N/A")
        with metric_cols[2]:
            st.metric("Avg Monthly Charges", f"${subset['MonthlyCharges'].mean():.2f}" if 'MonthlyCharges' in subset.columns else "N/A")
        with metric_cols[3]:
            st.metric("Avg Tenure", f"{subset['tenure'].mean():.1f} mo" if 'tenure' in subset.columns else "N/A")
        
        # Top customers in segment
        if 'estimated_clv' in subset.columns:
            st.markdown("**Top 10 Customers by CLV**")
            top10 = subset.nlargest(10, 'estimated_clv')[
                ['customerID', 'estimated_clv', 'MonthlyCharges', 'tenure', 'Contract', 'predicted_churn_prob']
            ]
            st.dataframe(
                top10.style.format({
                    'estimated_clv': '${:,.0f}',
                    'MonthlyCharges': '${:.2f}',
                    'predicted_churn_prob': '{:.1%}'
                }),
                use_container_width=True,
                hide_index=True
            )
    
    with col2:
        # Distribution charts
        if 'MonthlyCharges' in subset.columns:
            fig = px.histogram(subset, x='MonthlyCharges', nbins=20,
                             title="Monthly Charges Distribution")
            fig.update_layout(template="plotly_white", height=250)
            st.plotly_chart(fig, use_container_width=True)
        
        if 'tenure' in subset.columns:
            fig = px.histogram(subset, x='tenure', nbins=20,
                             title="Tenure Distribution")
            fig.update_layout(template="plotly_white", height=250)
            st.plotly_chart(fig, use_container_width=True)
        
        # Contract distribution
        if 'Contract' in subset.columns:
            contract_dist = subset['Contract'].value_counts().reset_index()
            contract_dist.columns = ['Contract', 'Count']
            fig = px.pie(contract_dist, values='Count', names='Contract', 
                        title="Contract Type Distribution", hole=0.4)
            fig.update_layout(template="plotly_white", height=300)
            st.plotly_chart(fig, use_container_width=True)
        
        # Payment method
        if 'PaymentMethod' in subset.columns:
            pm_dist = subset['PaymentMethod'].value_counts().reset_index()
            pm_dist.columns = ['PaymentMethod', 'Count']
            fig = px.bar(pm_dist, x='PaymentMethod', y='Count',
                        title="Payment Method Distribution")
            fig.update_layout(template="plotly_white", height=300, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    st.write("Segmentation page module - import in main app")