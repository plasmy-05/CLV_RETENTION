"""
Churn Prediction Dashboard Page.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
from typing import Optional, Dict, Any


def render_churn_page(data: pd.DataFrame, models_dir: Path):
    """Render the churn prediction page."""
    
    st.title("🎯 Churn Prediction")
    st.markdown("**Predict customer churn probability and analyze risk segments**")
    
    # Load model and preprocessor
    @st.cache_resource
    def load_artifacts():
        model_path = models_dir / "best_model.joblib"
        preprocessor_path = models_dir / "preprocessor.joblib"
        feature_names_path = models_dir / "feature_names.joblib"
        
        model = None
        preprocessor = None
        feature_names = None
        
        if model_path.exists():
            model = joblib.load(model_path)
        if preprocessor_path.exists():
            preprocessor = joblib.load(preprocessor_path)
        if feature_names_path.exists():
            feature_names = joblib.load(feature_names_path)
        
        return model, preprocessor, feature_names
    
    model, preprocessor, feature_names = load_artifacts()
    
    if model is None or preprocessor is None:
        st.error("Model or preprocessor not found. Please train the model first.")
        st.info("Run the training pipeline to generate model artifacts.")
        return
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("Prediction Settings")
        
        # Threshold slider
        threshold = st.slider(
            "Classification Threshold",
            0.0, 1.0, 0.5, 0.01,
            help="Customers above this probability are classified as high-risk"
        )
        
        # Risk categories
        st.markdown("**Risk Categories**")
        st.markdown(f"- **Very High**: > 70%")
        st.markdown(f"- **High**: 50-70%")
        st.markdown(f"- **Medium**: 30-50%")
        st.markdown(f"- **Low**: < 30%")
        
        # Show options
        show_all = st.checkbox("Show all customers", value=False)
        top_n = st.number_input("Top N by risk", 10, 1000, 100)
    
    # Prepare features for prediction
    # Drop target and ID columns
    X = data.drop(columns=['Churn', 'customerID'], errors='ignore')
    
    # Make predictions
    with st.spinner("Generating predictions..."):
        try:
            X_transformed = preprocessor.transform(X)
            churn_probs = model.predict_proba(X_transformed)[:, 1]
            churn_preds = (churn_probs >= threshold).astype(int)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return
    
    # Create results DataFrame
    results = data[['customerID']].copy()
    results['predicted_churn_prob'] = churn_probs
    results['predicted_churn'] = churn_preds
    results['actual_churn'] = data['Churn'] if 'Churn' in data.columns else None
    
    # Add risk category
    def categorize_risk(p):
        if p >= 0.7:
            return 'Very High'
        elif p >= 0.5:
            return 'High'
        elif p >= 0.3:
            return 'Medium'
        else:
            return 'Low'
    
    results['risk_category'] = results['predicted_churn_prob'].apply(categorize_risk)
    
    # Add key features for context
    for col in ['MonthlyCharges', 'tenure', 'Contract', 'PaymentMethod']:
        if col in data.columns:
            results[col] = data[col]
    
    # Summary metrics
    st.subheader("Prediction Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    high_risk = (results['predicted_churn_prob'] >= 0.5).sum()
    very_high = (results['predicted_churn_prob'] >= 0.7).sum()
    avg_prob = results['predicted_churn_prob'].mean()
    
    with col1:
        st.metric("High Risk (≥50%)", f"{high_risk:,}", f"{high_risk/len(results)*100:.1f}%")
    with col2:
        st.metric("Very High Risk (≥70%)", f"{very_high:,}", f"{very_high/len(results)*100:.1f}%")
    with col3:
        st.metric("Avg Churn Probability", f"{avg_prob:.1%}")
    with col4:
        if 'actual_churn' in results.columns:
            accuracy = (results['predicted_churn'] == results['actual_churn']).mean()
            st.metric("Accuracy @ Threshold", f"{accuracy:.1%}")
    
    # Risk distribution chart
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Risk Category Distribution")
        risk_counts = results['risk_category'].value_counts()
        # Ensure order
        order = ['Very High', 'High', 'Medium', 'Low']
        risk_counts = risk_counts.reindex(order).fillna(0)
        
        fig = go.Figure(go.Bar(
            x=risk_counts.index,
            y=risk_counts.values,
            marker_color=['#d62728', '#ff7f0e', '#ffbf00', '#2ca02c'],
            text=risk_counts.values.astype(int),
            textposition='auto'
        ))
        fig.update_layout(template="plotly_white", yaxis_title="Customers", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("Churn Probability Distribution")
        fig = px.histogram(
            results, x='predicted_churn_prob', nbins=30,
            labels={'predicted_churn_prob': 'Churn Probability', 'count': 'Customers'}
        )
        fig.add_vline(x=threshold, line_dash="dash", line_color="red", 
                     annotation_text=f"Threshold: {threshold:.2f}")
        fig.add_vline(x=0.5, line_dash="dash", line_color="orange", 
                     annotation_text="Default 0.5")
        fig.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix if actuals available
    if 'actual_churn' in results.columns:
        st.subheader("Confusion Matrix")
        
        cm = pd.crosstab(results['actual_churn'], results['predicted_churn'],
                        rownames=['Actual'], colnames=['Predicted'])
        
        fig = go.Figure(go.Heatmap(
            z=cm.values,
            x=['Pred: Retained', 'Pred: Churned'],
            y=['Actual: Retained', 'Actual: Churned'],
            colorscale='Blues',
            text=cm.values,
            texttemplate='%{text}',
            textfont={"size": 18}
        ))
        fig.update_layout(template="plotly_white", height=350)
        st.plotly_chart(fig, use_container_width=True)
        
        # Metrics
        tn, fp, fn, tp = cm.values.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.metric("Precision", f"{tp/(tp+fp):.1%}" if (tp+fp)>0 else "N/A")
        with mcol2:
            st.metric("Recall", f"{tp/(tp+fn):.1%}" if (tp+fn)>0 else "N/A")
        with mcol3:
            st.metric("F1 Score", f"{2*tp/(2*tp+fp+fn):.1%}" if (2*tp+fp+fn)>0 else "N/A")
        with mcol4:
            st.metric("Specificity", f"{tn/(tn+fp):.1%}" if (tn+fp)>0 else "N/A")
    
    # Customer predictions table
    st.subheader("Customer Predictions")
    
    # Filter options
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        risk_filter = st.multiselect(
            "Filter by Risk Category",
            ['Very High', 'High', 'Medium', 'Low'],
            default=['Very High', 'High'] if not show_all else ['Very High', 'High', 'Medium', 'Low']
        )
    with filter_col2:
        sort_by = st.selectbox("Sort by", 
                              ['predicted_churn_prob', 'MonthlyCharges', 'tenure'],
                              format_func=lambda x: {'predicted_churn_prob': 'Churn Probability',
                                                    'MonthlyCharges': 'Monthly Charges',
                                                    'tenure': 'Tenure'}[x])
    
    # Apply filters
    display_results = results[results['risk_category'].isin(risk_filter)].copy()
    display_results = display_results.sort_values(sort_by, ascending=False)
    
    if not show_all:
        display_results = display_results.head(top_n)
    
    # Format for display
    display_cols = ['customerID', 'predicted_churn_prob', 'risk_category', 
                   'predicted_churn', 'MonthlyCharges', 'tenure', 'Contract', 'PaymentMethod']
    display_cols = [c for c in display_cols if c in display_results.columns]
    
    st.dataframe(
        display_results[display_cols].style.format({
            'predicted_churn_prob': '{:.1%}',
            'MonthlyCharges': '${:.2f}'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Download button
    csv = results.to_csv(index=False)
    st.download_button(
        "📥 Download Predictions CSV",
        csv,
        "churn_predictions.csv",
        "text/csv",
        use_container_width=True
    )
    
    # Threshold analysis
    st.markdown("---")
    st.subheader("Threshold Analysis")
    
    # Calculate metrics at different thresholds
    thresholds = np.linspace(0.1, 0.9, 17)
    threshold_metrics = []
    
    for thresh in thresholds:
        preds = (churn_probs >= thresh).astype(int)
        if 'actual_churn' in results.columns:
            from sklearn.metrics import precision_score, recall_score, f1_score
            try:
                prec = precision_score(results['actual_churn'], preds, zero_division=0)
                rec = recall_score(results['actual_churn'], preds, zero_division=0)
                f1 = f1_score(results['actual_churn'], preds, zero_division=0)
            except:
                prec = rec = f1 = 0
        else:
            prec = rec = f1 = 0
        
        n_pred = preds.sum()
        threshold_metrics.append({
            'threshold': thresh,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'predicted_churn': n_pred
        })
    
    thresh_df = pd.DataFrame(threshold_metrics)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresh_df['threshold'], y=thresh_df['precision'],
                            mode='lines+markers', name='Precision', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=thresh_df['threshold'], y=thresh_df['recall'],
                            mode='lines+markers', name='Recall', line=dict(color='red')))
    fig.add_trace(go.Scatter(x=thresh_df['threshold'], y=thresh_df['f1'],
                            mode='lines+markers', name='F1', line=dict(color='green')))
    
    fig.add_vline(x=threshold, line_dash="dash", line_color="black", 
                 annotation_text=f"Current: {threshold:.2f}")
    
    fig.update_layout(
        title="Precision, Recall, F1 vs Threshold",
        xaxis_title="Threshold", yaxis_title="Score",
        template="plotly_white", height=400
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance (if available)
    if hasattr(model, 'feature_importances_') and feature_names:
        st.subheader("Top Feature Importances")
        
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            'feature': feature_names[:len(importances)],
            'importance': importances
        }).sort_values('importance', ascending=True).tail(15)
        
        fig = px.bar(imp_df, x='importance', y='feature', orientation='h',
                    title="Feature Importance (Built-in)")
        fig.update_layout(template="plotly_white", height=450, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    st.write("Churn page module - import in main app")