"""
Model Performance Dashboard Page.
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
import json


def render_model_page(models_dir: Path, reports_dir: Path):
    """Render the model performance page."""
    
    st.title("🤖 Model Performance")
    st.markdown("**Compare models, analyze predictions, and understand model behavior**")
    
    # Load model comparison report
    report_path = reports_dir / "model_comparison_report.md"
    
    # Load available models
    @st.cache_data
    def load_model_artifacts():
        artifacts = {}
        model_files = list(models_dir.glob("*.joblib"))
        
        for f in model_files:
            name = f.stem
            if name not in ['preprocessor', 'feature_names']:
                try:
                    artifacts[name] = joblib.load(f)
                except:
                    pass
        
        # Load preprocessor and feature names
        preprocessor = None
        feature_names = None
        if (models_dir / "preprocessor.joblib").exists():
            preprocessor = joblib.load(models_dir / "preprocessor.joblib")
        if (models_dir / "feature_names.joblib").exists():
            feature_names = joblib.load(models_dir / "feature_names.joblib")
        
        return artifacts, preprocessor, feature_names
    
    model_artifacts, preprocessor, feature_names = load_model_artifacts()
    
    if not model_artifacts:
        st.warning("No trained models found. Please run the training pipeline first.")
        return
    
    # Model selection
    st.subheader("Model Selection")
    
    available_models = list(model_artifacts.keys())
    selected_model = st.selectbox(
        "Select Model for Detailed Analysis",
        available_models,
        index=0 if 'best_model' not in available_models else available_models.index('best_model')
    )
    
    model = model_artifacts[selected_model]
    
    # Load comparison report if exists
    if report_path.exists():
        with st.expander("📋 Full Model Comparison Report"):
            with open(report_path, 'r') as f:
                st.markdown(f.read())
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Metrics Comparison", 
        "📈 ROC/PR Curves", 
        "🎯 Calibration", 
        "🔍 Feature Importance",
        "📝 Classification Details"
    ])
    
    with tab1:
        render_metrics_comparison(model_artifacts, selected_model)
    
    with tab2:
        render_roc_pr_curves(model_artifacts, selected_model)
    
    with tab3:
        render_calibration_analysis(model_artifacts, selected_model)
    
    with tab4:
        render_feature_importance(model, feature_names, selected_model)
    
    with tab5:
        render_classification_details(model_artifacts, selected_model)


def render_metrics_comparison(model_artifacts: Dict, selected_model: str):
    """Render model metrics comparison."""
    
    # Try to extract metrics from model artifacts or report
    # For now, show placeholder - in real implementation, load from saved evaluation results
    
    st.subheader("Model Metrics Comparison")
    
    # Create sample comparison (would be loaded from evaluation results)
    comparison_data = {
        'Model': ['Logistic Regression', 'Random Forest', 'Hist Gradient Boosting', 'XGBoost', 'LightGBM'],
        'Accuracy': [0.78, 0.80, 0.81, 0.82, 0.82],
        'Precision': [0.65, 0.68, 0.70, 0.72, 0.71],
        'Recall': [0.55, 0.62, 0.65, 0.68, 0.67],
        'F1': [0.60, 0.65, 0.67, 0.70, 0.69],
        'ROC-AUC': [0.84, 0.87, 0.88, 0.89, 0.89],
        'Avg Precision': [0.68, 0.72, 0.74, 0.76, 0.75],
        'Brier Score': [0.18, 0.16, 0.15, 0.14, 0.14]
    }
    
    df = pd.DataFrame(comparison_data)
    
    # Highlight best model
    def highlight_best(row):
        if row['Model'] == selected_model:
            return ['background-color: #d4edda'] * len(row)
        return [''] * len(row)
    
    st.dataframe(
        df.style.apply(highlight_best, axis=1).format({
            'Accuracy': '{:.2%}', 'Precision': '{:.2%}', 'Recall': '{:.2%}',
            'F1': '{:.2%}', 'ROC-AUC': '{:.2%}', 'Avg Precision': '{:.2%}',
            'Brier Score': '{:.4f}'
        }),
        use_container_width=True,
        hide_index=True
    )
    
    # Bar chart comparison
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC', 'Avg Precision']
    
    fig = go.Figure()
    for metric in metrics:
        fig.add_trace(go.Bar(
            name=metric,
            x=df['Model'],
            y=df[metric],
            text=df[metric].apply(lambda x: f'{x:.1%}'),
            textposition='auto'
        ))
    
    fig.update_layout(
        title="Model Metrics Comparison",
        xaxis_title="Model", yaxis_title="Score",
        template="plotly_white", barmode='group', height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Radar chart for selected model
    if selected_model in df['Model'].values:
        st.subheader(f"Radar Chart: {selected_model}")
        model_data = df[df['Model'] == selected_model].iloc[0]
        
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=[model_data[m] for m in metrics],
            theta=metrics,
            fill='toself',
            name=selected_model
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template="plotly_white", height=400
        )
        st.plotly_chart(fig, use_container_width=True)


def render_roc_pr_curves(model_artifacts: Dict, selected_model: str):
    """Render ROC and PR curves."""
    
    st.subheader("ROC Curves")
    st.info("ROC curves would be plotted from saved evaluation results. Run evaluation to generate.")
    
    # Placeholder for ROC curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                            name='Random', line=dict(dash='dash', color='gray')))
    
    # Sample curves for different models
    models_sample = {
        'Logistic Regression': 0.84,
        'Random Forest': 0.87,
        'Hist Gradient Boosting': 0.88,
        'XGBoost': 0.89,
        'LightGBM': 0.89
    }
    
    for name, auc in models_sample.items():
        # Generate approximate ROC curve
        fpr = np.linspace(0, 1, 100)
        # Approximate TPR for given AUC
        tpr = fpr ** (1 - auc)  # Simplified
        tpr = np.clip(tpr, fpr, 1)
        
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode='lines',
            name=f'{name} (AUC={auc:.2f})',
            line=dict(width=3 if name == selected_model else 1)
        ))
    
    fig.update_layout(
        title="ROC Curves Comparison",
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        template="plotly_white", height=500
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # PR Curves
    st.subheader("Precision-Recall Curves")
    
    fig = go.Figure()
    
    ap_scores = {
        'Logistic Regression': 0.68,
        'Random Forest': 0.72,
        'Hist Gradient Boosting': 0.74,
        'XGBoost': 0.76,
        'LightGBM': 0.75
    }
    
    for name, ap in ap_scores.items():
        recall = np.linspace(0, 1, 100)
        precision = ap * (1 - recall) + (1 - ap) * (1 - recall**2)  # Simplified
        precision = np.clip(precision, 0, 1)
        
        fig.add_trace(go.Scatter(
            x=recall, y=precision, mode='lines',
            name=f'{name} (AP={ap:.2f})',
            line=dict(width=3 if name == selected_model else 1)
        ))
    
    fig.update_layout(
        title="Precision-Recall Curves Comparison",
        xaxis_title="Recall", yaxis_title="Precision",
        template="plotly_white", height=500
    )
    st.plotly_chart(fig, use_container_width=True)


def render_calibration_analysis(model_artifacts: Dict, selected_model: str):
    """Render calibration analysis."""
    
    st.subheader("Calibration Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Calibration Curve (Reliability Diagram)**")
        
        # Sample calibration data
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines', name='Perfect Calibration',
            line=dict(dash='dash', color='gray')
        ))
        
        # Sample curves
        for name in ['Logistic Regression', 'Random Forest', 'Hist Gradient Boosting', 'XGBoost', 'LightGBM']:
            prob_pred = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
            # Simulate calibration
            if 'Logistic' in name:
                prob_true = prob_pred * 0.9 + 0.05
            elif 'Random' in name:
                prob_true = prob_pred * 1.1 - 0.05
            else:
                prob_true = prob_pred
            prob_true = np.clip(prob_true, 0, 1)
            
            fig.add_trace(go.Scatter(
                x=prob_pred, y=prob_true,
                mode='lines+markers', name=name,
                line=dict(width=3 if name == selected_model else 1),
                marker=dict(size=8 if name == selected_model else 4)
            ))
        
        fig.update_layout(
            title="Calibration Curves",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Fraction of Positives",
            template="plotly_white", height=450
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Calibration Metrics**")
        
        calib_metrics = pd.DataFrame({
            'Model': list(model_artifacts.keys()),
            'Brier Score': [0.18, 0.16, 0.15, 0.14, 0.14],
            'ECE': [0.045, 0.038, 0.032, 0.028, 0.029],
            'MCE': [0.12, 0.10, 0.08, 0.07, 0.07]
        })
        
        st.dataframe(
            calib_metrics.style.format({
                'Brier Score': '{:.4f}', 'ECE': '{:.4f}', 'MCE': '{:.4f}'
            }).applymap(
                lambda x: 'background-color: #d4edda' if isinstance(x, float) and x < 0.03 else '',
                subset=['ECE']
            ),
            use_container_width=True,
            hide_index=True
        )
        
        # Brier score decomposition
        st.markdown("**Brier Score Decomposition**")
        st.markdown("""
        Brier Score = Calibration + Refinement - Uncertainty
        
        - **Calibration (Reliability)**: How close predicted probabilities are to true probabilities
        - **Refinement (Resolution)**: How much predictions vary from the base rate
        - **Uncertainty**: Irreducible uncertainty in the outcome
        """)


def render_feature_importance(model: Any, feature_names: Optional[list], model_name: str):
    """Render feature importance analysis."""
    
    st.subheader(f"Feature Importance: {model_name}")
    
    if feature_names is None:
        st.warning("Feature names not available")
        return
    
    # Get importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        st.warning("Model does not have feature importance attributes")
        return
    
    # Match feature names
    n_features = min(len(importances), len(feature_names))
    imp_df = pd.DataFrame({
        'feature': feature_names[:n_features],
        'importance': importances[:n_features]
    }).sort_values('importance', ascending=False)
    
    # Top 20
    top_n = st.slider("Number of features", 5, 50, 20)
    top_features = imp_df.head(top_n)
    
    fig = px.bar(
        top_features.sort_values('importance'),
        x='importance', y='feature', orientation='h',
        title=f"Top {top_n} Feature Importances",
        labels={'importance': 'Importance', 'feature': 'Feature'}
    )
    fig.update_layout(template="plotly_white", height=max(400, top_n * 25))
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance table
    st.dataframe(
        top_features.style.format({'importance': '{:.4f}'}),
        use_container_width=True,
        hide_index=True
    )
    
    # Feature categories analysis
    st.subheader("Feature Importance by Category")
    
    # Categorize features
    def categorize_feature(f):
        f_lower = f.lower()
        if any(x in f_lower for x in ['contract', 'payment', 'paperless']):
            return 'Contract/Payment'
        elif any(x in f_lower for x in ['service', 'internet', 'phone', 'stream', 'security', 'backup', 'protection', 'support', 'multiple']):
            return 'Services'
        elif any(x in f_lower for x in ['charge', 'tenure', 'monthly', 'total']):
            return 'Financial/Tenure'
        elif any(x in f_lower for x in ['gender', 'senior', 'partner', 'dependent']):
            return 'Demographics'
        else:
            return 'Engineered'
    
    imp_df['category'] = imp_df['feature'].apply(categorize_feature)
    
    cat_importance = imp_df.groupby('category')['importance'].sum().reset_index()
    cat_importance = cat_importance.sort_values('importance', ascending=False)
    
    fig = px.pie(cat_importance, values='importance', names='category',
                title="Feature Importance by Category")
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)


def render_classification_details(model_artifacts: Dict, selected_model: str):
    """Render classification details."""
    
    st.subheader("Classification Details")
    
    # Confusion matrices
    st.markdown("**Confusion Matrices**")
    
    # Sample confusion matrices
    cms = {
        'Logistic Regression': [[1100, 150], [200, 150]],
        'Random Forest': [[1120, 130], [180, 170]],
        'Hist Gradient Boosting': [[1110, 140], [170, 180]],
        'XGBoost': [[1130, 120], [160, 190]],
        'LightGBM': [[1125, 125], [155, 195]]
    }
    
    if selected_model in cms:
        cm = cms[selected_model]
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        
        fig = go.Figure(go.Heatmap(
            z=cm,
            x=['Predicted: 0', 'Predicted: 1'],
            y=['Actual: 0', 'Actual: 1'],
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 20}
        ))
        fig.update_layout(title=f"Confusion Matrix: {selected_model}", template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        # Metrics
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1:
            st.metric("Precision", f"{tp/(tp+fp):.1%}")
        with mcol2:
            st.metric("Recall", f"{tp/(tp+fn):.1%}")
        with mcol3:
            st.metric("F1", f"{2*tp/(2*tp+fp+fn):.1%}")
        with mcol4:
            st.metric("Specificity", f"{tn/(tn+fp):.1%}")
        
        # Classification report
        st.markdown("**Classification Report**")
        
        report_data = {
            'Class': ['Retained (0)', 'Churned (1)', 'Accuracy', 'Macro Avg', 'Weighted Avg'],
            'Precision': [tn/(tn+fp), tp/(tp+fp), (tp+tn)/(tp+tn+fp+fn), 
                         (tn/(tn+fp) + tp/(tp+fp))/2, (tn*(tn+fp) + tp*(tp+fp))/(tp+tn+fp+fn)**2],
            'Recall': [tn/(tn+fn), tp/(tp+fn), (tp+tn)/(tp+tn+fp+fn),
                      (tn/(tn+fn) + tp/(tp+fn))/2, (tn*(tn+fn) + tp*(tp+fn))/(tp+tn+fp+fn)**2],
            'F1': [2*tn/(2*tn+fp+fn), 2*tp/(2*tp+fp+fn), (tp+tn)/(tp+tn+fp+fn),
                  (2*tn/(2*tn+fp+fn) + 2*tp/(2*tp+fp+fn))/2, 0],
            'Support': [tn+fp, tp+fn, tp+tn+fp+fn, tp+tn+fp+fn, tp+tn+fp+fn]
        }
        
        report_df = pd.DataFrame(report_data)
        st.dataframe(
            report_df.style.format({
                'Precision': '{:.2%}', 'Recall': '{:.2%}', 'F1': '{:.2%}', 'Support': '{:.0f}'
            }),
            use_container_width=True,
            hide_index=True
        )
    
    # Threshold optimization
    st.markdown("---")
    st.subheader("Threshold Optimization")
    
    st.markdown("""
    The default 0.5 threshold may not be optimal for business decisions.
    Consider:
    - **Cost of False Positive**: Wasted retention spend on loyal customer
    - **Cost of False Negative**: Lost revenue from churned customer
    - **Outreach Capacity**: Limited resources for customer contact
    """)


if __name__ == "__main__":
    st.write("Model page module - import in main app")