"""
Exploratory Data Analysis Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional


def render_eda_page(data: pd.DataFrame):
    """Render the EDA page with interactive visualizations."""
    
    st.title("🔬 Exploratory Data Analysis")
    st.markdown("**Interactive exploration of customer behavior and churn patterns**")
    
    # Sidebar filters
    with st.sidebar:
        st.subheader("EDA Filters")
        
        # Categorical features for analysis
        cat_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
        cat_cols = [c for c in cat_cols if c not in ['customerID', 'Churn']]
        
        selected_cat = st.selectbox(
            "Select Categorical Feature",
            cat_cols,
            index=cat_cols.index('Contract') if 'Contract' in cat_cols else 0
        )
        
        # Numerical features
        num_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        num_cols = [c for c in num_cols if c not in ['customerID', 'SeniorCitizen', 'Churn']]
        
        selected_num = st.selectbox(
            "Select Numerical Feature",
            num_cols,
            index=num_cols.index('tenure') if 'tenure' in num_cols else 0
        )
        
        # Churn filter
        if 'Churn' in data.columns:
            churn_filter = st.radio(
                "Filter by Churn Status",
                ["All", "Churned Only", "Retained Only"],
                horizontal=True
            )
        else:
            churn_filter = "All"
    
    # Apply filter
    filtered_data = data.copy()
    if churn_filter == "Churned Only" and 'Churn' in filtered_data.columns:
        filtered_data = filtered_data[filtered_data['Churn'] == 1]
    elif churn_filter == "Retained Only" and 'Churn' in filtered_data.columns:
        filtered_data = filtered_data[filtered_data['Churn'] == 0]
    
    st.info(f"Showing {len(filtered_data):,} of {len(data):,} customers")
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Churn Overview", 
        "🏷️ Categorical Analysis", 
        "📈 Numerical Analysis", 
        "🔗 Correlations",
        "📱 Services"
    ])
    
    with tab1:
        render_churn_overview(filtered_data, data)
    
    with tab2:
        render_categorical_analysis(filtered_data, selected_cat)
    
    with tab3:
        render_numerical_analysis(filtered_data, selected_num)
    
    with tab4:
        render_correlation_analysis(filtered_data)
    
    with tab5:
        render_service_analysis(filtered_data)


def render_churn_overview(filtered_data: pd.DataFrame, full_data: pd.DataFrame):
    """Render churn overview charts."""
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Distribution")
        if 'Churn' in filtered_data.columns:
            churn_counts = filtered_data['Churn'].value_counts()
            fig = go.Figure(go.Bar(
                x=['Retained (0)', 'Churned (1)'],
                y=[churn_counts.get(0, 0), churn_counts.get(1, 0)],
                marker_color=['#2ca02c', '#d62728'],
                text=[f"{churn_counts.get(0, 0):,}", f"{churn_counts.get(1, 0):,}"],
                textposition='auto'
            ))
            fig.update_layout(template="plotly_white", yaxis_title="Count", height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Churn Rate by Key Segments")
        if 'Churn' in full_data.columns:
            # Contract
            contract_churn = full_data.groupby('Contract')['Churn'].mean().reset_index()
            contract_churn['Churn'] *= 100
            
            fig = px.bar(
                contract_churn, x='Contract', y='Churn',
                color='Contract', text=contract_churn['Churn'].round(1).astype(str) + '%',
                labels={'Churn': 'Churn Rate (%)'}
            )
            fig.update_layout(template="plotly_white", height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


def render_categorical_analysis(data: pd.DataFrame, selected_cat: str):
    """Render categorical feature analysis."""
    
    st.subheader(f"Churn Analysis: {selected_cat}")
    
    if selected_cat not in data.columns or 'Churn' not in data.columns:
        st.warning("Required columns not available")
        return
    
    # Churn rate by category
    churn_by_cat = data.groupby(selected_cat)['Churn'].agg(['mean', 'count']).reset_index()
    churn_by_cat.columns = [selected_cat, 'churn_rate', 'count']
    churn_by_cat['churn_pct'] = churn_by_cat['churn_rate'] * 100
    churn_by_cat = churn_by_cat.sort_values('churn_rate')
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=churn_by_cat[selected_cat],
            y=churn_by_cat['churn_pct'],
            text=churn_by_cat['churn_pct'].round(1).astype(str) + '%',
            textposition='auto',
            marker_color=px.colors.sequential.Reds,
            name='Churn Rate'
        ))
        fig.add_trace(go.Scatter(
            x=churn_by_cat[selected_cat],
            y=churn_by_cat['count'],
            mode='lines+markers',
            name='Count',
            yaxis='y2',
            line=dict(color='blue', width=2),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title=f"Churn Rate by {selected_cat}",
            xaxis_title=selected_cat,
            yaxis_title="Churn Rate (%)",
            yaxis2=dict(title="Count", overlaying='y', side='right'),
            template="plotly_white",
            height=450
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Summary Statistics**")
        st.dataframe(
            churn_by_cat[[selected_cat, 'count', 'churn_pct']].rename(
                columns={'count': 'Customers', 'churn_pct': 'Churn Rate %'}
            ),
            use_container_width=True,
            hide_index=True
        )
        
        # Distribution
        st.markdown("**Category Distribution**")
        dist = data[selected_cat].value_counts().reset_index()
        dist.columns = [selected_cat, 'count']
        fig_pie = px.pie(dist, values='count', names=selected_cat, hole=0.4)
        fig_pie.update_layout(template="plotly_white", height=300)
        st.plotly_chart(fig_pie, use_container_width=True)


def render_numerical_analysis(data: pd.DataFrame, selected_num: str):
    """Render numerical feature analysis."""
    
    st.subheader(f"Churn Analysis: {selected_num}")
    
    if selected_num not in data.columns or 'Churn' not in data.columns:
        st.warning("Required columns not available")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Distribution by churn
        fig = go.Figure()
        for churn_val, name, color in [(0, 'Retained', '#2ca02c'), (1, 'Churned', '#d62728')]:
            subset = data[data['Churn'] == churn_val][selected_num]
            fig.add_trace(go.Histogram(
                x=subset, name=name, opacity=0.7, nbinsx=30,
                marker_color=color, legendgroup=name
            ))
        fig.update_layout(
            title=f"{selected_num} Distribution by Churn",
            xaxis_title=selected_num, yaxis_title="Count",
            template="plotly_white", barmode='overlay', height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Box plot
        fig = go.Figure()
        for churn_val, name, color in [(0, 'Retained', '#2ca02c'), (1, 'Churned', '#d62728')]:
            subset = data[data['Churn'] == churn_val][selected_num]
            fig.add_trace(go.Box(
                y=subset, name=name, marker_color=color, boxpoints='outliers'
            ))
        fig.update_layout(
            title=f"{selected_num} Box Plot by Churn",
            yaxis_title=selected_num,
            template="plotly_white", height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Churn rate by quantile bins
    st.subheader(f"Churn Rate by {selected_num} (Quantile Bins)")
    
    n_bins = st.slider("Number of bins", 5, 30, 15)
    
    df_copy = data[[selected_num, 'Churn']].copy()
    df_copy['bin'] = pd.qcut(df_copy[selected_num], q=n_bins, duplicates='drop')
    
    churn_by_bin = df_copy.groupby('bin', observed=True)['Churn'].agg(['mean', 'count']).reset_index()
    churn_by_bin.columns = ['bin', 'churn_rate', 'count']
    churn_by_bin['churn_pct'] = churn_by_bin['churn_rate'] * 100
    churn_by_bin['bin_str'] = churn_by_bin['bin'].astype(str)
    churn_by_bin['bin_mid'] = churn_by_bin['bin'].apply(lambda x: (x.left + x.right) / 2)
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=churn_by_bin['bin_str'], y=churn_by_bin['churn_pct'],
        name='Churn Rate %', marker_color='red', opacity=0.7
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=churn_by_bin['bin_str'], y=churn_by_bin['count'],
        mode='lines+markers', name='Count', line=dict(color='blue'),
        yaxis='y2'
    ), secondary_y=True)
    
    fig.update_layout(
        title=f"Churn Rate by {selected_num} Bins",
        xaxis_title=f"{selected_num} Bins", xaxis_tickangle=-45,
        yaxis_title="Churn Rate (%)",
        yaxis2_title="Customer Count",
        template="plotly_white", height=450
    )
    st.plotly_chart(fig, use_container_width=True)


def render_correlation_analysis(data: pd.DataFrame):
    """Render correlation analysis."""
    
    st.subheader("Feature Correlations")
    
    # Numerical correlations
    num_data = data.select_dtypes(include=[np.number])
    if len(num_data.columns) < 2:
        st.warning("Not enough numerical features for correlation")
        return
    
    corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
    corr_matrix = num_data.corr(method=corr_method)
    
    # Full heatmap
    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr_matrix.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10}
    ))
    fig.update_layout(
        title=f"Feature Correlation Heatmap ({corr_method.capitalize()})",
        template="plotly_white",
        width=700, height=700
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Top correlations with Churn
    if 'Churn' in corr_matrix.columns:
        st.subheader("Top Correlations with Churn")
        churn_corr = corr_matrix['Churn'].drop('Churn').abs().sort_values(ascending=False).head(15)
        churn_corr_signed = corr_matrix['Churn'].loc[churn_corr.index]
        
        fig = go.Figure(go.Bar(
            x=churn_corr_signed.values,
            y=churn_corr_signed.index,
            orientation='h',
            marker_color=['red' if c < 0 else 'blue' for c in churn_corr_signed],
            text=churn_corr_signed.values.round(3),
            textposition='auto'
        ))
        fig.update_layout(
            title="Top 15 Feature Correlations with Churn",
            xaxis_title="Correlation Coefficient",
            template="plotly_white",
            height=500,
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig, use_container_width=True)


def render_service_analysis(data: pd.DataFrame):
    """Render service subscription analysis."""
    
    st.subheader("Service Subscription Analysis")
    
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    service_cols = [c for c in service_cols if c in data.columns]
    
    if not service_cols:
        st.warning("No service columns found")
        return
    
    if 'Churn' not in data.columns:
        st.warning("Churn column not available")
        return
    
    # Calculate churn rate for each service/value combination
    service_data = []
    for col in service_cols:
        for val in data[col].unique():
            subset = data[data[col] == val]
            if len(subset) >= 10:
                service_data.append({
                    'Service': col,
                    'Subscription': val,
                    'Churn Rate %': subset['Churn'].mean() * 100,
                    'Customers': len(subset)
                })
    
    if not service_data:
        st.warning("Insufficient data for service analysis")
        return
    
    svc_df = pd.DataFrame(service_data)
    
    # Grouped bar chart
    fig = px.bar(
        svc_df, x='Service', y='Churn Rate %', color='Subscription',
        title="Churn Rate by Service Subscription",
        labels={'Churn Rate %': 'Churn Rate (%)'},
        template="plotly_white",
        barmode='group'
    )
    fig.update_layout(height=500, xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)
    
    # Service count analysis
    st.subheader("Number of Services vs Churn")
    
    # Count active services per customer
    service_indicators = []
    for col in service_cols:
        if col in ["PhoneService", "InternetService"]:
            indicator = (data[col] == "Yes").astype(int)
            if col == "InternetService":
                indicator = (data[col] != "No").astype(int)
        else:
            indicator = (data[col] == "Yes").astype(int)
        service_indicators.append(indicator)
    
    if service_indicators:
        data = data.copy()
        data['service_count'] = sum(service_indicators)
        
        svc_count_churn = data.groupby('service_count')['Churn'].agg(['mean', 'count']).reset_index()
        svc_count_churn.columns = ['service_count', 'churn_rate', 'count']
        svc_count_churn['churn_pct'] = svc_count_churn['churn_rate'] * 100
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=svc_count_churn['service_count'], y=svc_count_churn['churn_pct'],
            text=svc_count_churn['churn_pct'].round(1).astype(str) + '%',
            textposition='auto', marker_color='purple', name='Churn Rate'
        ))
        fig.add_trace(go.Scatter(
            x=svc_count_churn['service_count'], y=svc_count_churn['count'],
            mode='lines+markers', name='Count', yaxis='y2',
            line=dict(color='green', width=2), marker=dict(size=8)
        ))
        fig.update_layout(
            title="Churn Rate by Number of Subscribed Services",
            xaxis_title="Service Count", yaxis_title="Churn Rate (%)",
            yaxis2=dict(title="Customers", overlaying='y', side='right'),
            template="plotly_white", height=400
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    st.write("EDA page module - import in main app")