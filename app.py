"""
Main Streamlit Application for AI Customer CLV & Retention Predictor.
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from config import (
    PROJECT_ROOT, DATA_DIR, RAW_DATA_DIR, MODELS_DIR, REPORTS_DIR,
    DASHBOARD_CONFIG, DATA_CONFIG
)
from src.data_loader import DataLoader
from src.feature_engineering import engineer_features
from src.clv_calculator import calculate_clv_simple
from src.customer_segmentation import segment_customers

# Page modules
from dashboard.overview import render_overview_page
from dashboard.eda_page import render_eda_page
from dashboard.churn_page import render_churn_page
from dashboard.clv_page import render_clv_page
from dashboard.segmentation_page import render_segmentation_page
from dashboard.retention_page import render_retention_page
from dashboard.model_page import render_model_page


# Page configuration
st.set_page_config(
    page_title=DASHBOARD_CONFIG.page_title,
    page_icon=DASHBOARD_CONFIG.page_icon,
    layout=DASHBOARD_CONFIG.layout,
    initial_sidebar_state=DASHBOARD_CONFIG.initial_sidebar_state
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background-color: #f0f2f6;
        border-radius: 4px 4px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(filepath: Path = None) -> pd.DataFrame:
    """Load and preprocess the Telco dataset."""
    loader = DataLoader(filepath)
    df = loader.load_data()
    df = loader.preprocess_initial()
    df = engineer_features(df)
    return df


@st.cache_data
def calculate_clv(data: pd.DataFrame, assumptions: dict = None) -> pd.DataFrame:
    """Calculate CLV for the dataset."""
    if assumptions is None:
        assumptions = {
            'gross_margin_pct': 0.30,
            'discount_rate_annual': 0.10,
            'servicing_cost_monthly': 5.0,
            'time_horizon_months': 24,
            'recoverable_clv_pct': 0.80
        }
    return calculate_clv_simple(data, assumptions)


@st.cache_data
def segment_data(data: pd.DataFrame, clv_data: pd.DataFrame) -> pd.DataFrame:
    """Perform customer segmentation."""
    if 'estimated_clv' in clv_data.columns and 'predicted_churn_prob' in clv_data.columns:
        merged = data.copy()
        merged['estimated_clv'] = clv_data['estimated_clv']
        merged['predicted_churn_prob'] = clv_data['predicted_churn_prob']
        return segment_customers(merged)
    return data


def main():
    """Main application entry point."""
    
    # Sidebar - Navigation
    with st.sidebar:
        st.markdown(f"# {DASHBOARD_CONFIG.page_icon} {DASHBOARD_CONFIG.page_title}")
        st.markdown("---")
        
        # Data loading section
        st.subheader("📁 Data")
        
        # Default data path
        default_path = RAW_DATA_DIR / "telco_customer_churn.csv"
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Telco Churn CSV",
            type=['csv'],
            help="Upload the IBM Telco Customer Churn dataset from Kaggle"
        )
        
        if uploaded_file:
            data_path = uploaded_file
            st.success("File uploaded successfully!")
        elif default_path.exists():
            data_path = default_path
            st.info(f"Using default dataset: {default_path.name}")
        else:
            st.warning("No dataset found. Please upload the Telco Churn CSV.")
            st.markdown("""
            **To get started:**
            1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
            2. Upload it using the file uploader above
            3. Or place it at `data/raw/telco_customer_churn.csv`
            """)
            return
        
        st.markdown("---")
        
        # Page navigation
        st.subheader("📄 Navigation")
        
        pages = {
            "📊 Executive Overview": "overview",
            "🔬 Exploratory Data Analysis": "eda",
            "🎯 Churn Prediction": "churn",
            "💰 CLV Analytics": "clv",
            "👥 Customer Segmentation": "segmentation",
            "🎯 Retention Recommendations": "retention",
            "🤖 Model Performance": "model"
        }
        
        # Initialize session state for page
        if 'page' not in st.session_state:
            st.session_state.page = "overview"
        
        for label, key in pages.items():
            if st.button(label, use_container_width=True, 
                        type="primary" if st.session_state.page == key else "secondary"):
                st.session_state.page = key
                st.rerun()
        
        st.markdown("---")
        
        # Model status
        st.subheader("🤖 Model Status")
        if MODELS_DIR.exists():
            model_files = list(MODELS_DIR.glob("*.joblib"))
            if model_files:
                st.success(f"✅ {len(model_files)} model artifacts found")
                for f in model_files[:3]:
                    st.caption(f"  • {f.name}")
                if len(model_files) > 3:
                    st.caption(f"  • ... and {len(model_files)-3} more")
            else:
                st.warning("⚠️ No trained models found")
                st.caption("Run training pipeline to generate models")
        else:
            st.warning("⚠️ Models directory not found")
        
        st.markdown("---")
        st.caption("AI Customer CLV & Retention Predictor v1.0")
        st.caption("Built with Streamlit, scikit-learn, XGBoost, LightGBM, SHAP")
    
    # Load data
    with st.spinner("Loading and preprocessing data..."):
        data = load_data(data_path)
    
    # Calculate CLV
    with st.spinner("Calculating Customer Lifetime Value..."):
        clv_data = calculate_clv(data)
    
    # Segment customers
    with st.spinner("Segmenting customers..."):
        segmented_data = segment_data(data, clv_data)
    
    # Route to selected page
    page = st.session_state.page
    
    if page == "overview":
        render_overview_page(data, clv_data, clv_data)
    
    elif page == "eda":
        render_eda_page(data)
    
    elif page == "churn":
        render_churn_page(data, MODELS_DIR)
    
    elif page == "clv":
        render_clv_page(data, clv_data)
    
    elif page == "segmentation":
        render_segmentation_page(data, segmented_data)
    
    elif page == "retention":
        render_retention_page(data, segmented_data)
    
    elif page == "model":
        render_model_page(MODELS_DIR, REPORTS_DIR)


if __name__ == "__main__":
    main()