"""
Configuration for the AI Customer Lifetime Value & Retention Predictor project.
"""
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Default dataset path (user should place the Telco Churn CSV here)
DEFAULT_DATA_PATH = RAW_DATA_DIR / "telco_customer_churn.csv"

# Ensure directories exist
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    target_column: str = "Churn"
    id_column: str = "customerID"
    positive_class: str = "Yes"
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True


@dataclass
class ModelConfig:
    """Model training configuration."""
    cv_folds: int = 5
    scoring: str = "roc_auc"
    n_iter_random_search: int = 50
    random_state: int = 42
    n_jobs: int = -1
    
    # Class imbalance handling
    use_class_weights: bool = True
    use_smote: bool = False  # Only apply after train-test split
    
    # Models to train
    models: List[str] = None
    
    def __post_init__(self):
        if self.models is None:
            self.models = ["logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost", "lightgbm"]


@dataclass
class CalibrationConfig:
    """Probability calibration configuration."""
    method: str = "isotonic"  # "sigmoid" or "isotonic"
    cv: int = 5
    threshold_range: tuple = (0.1, 0.9)
    threshold_steps: int = 50


@dataclass
class CLVConfig:
    """Customer Lifetime Value calculation configuration."""
    # Financial assumptions (configurable via dashboard)
    gross_margin_pct: float = 0.30  # 30% gross margin
    discount_rate_annual: float = 0.10  # 10% annual discount rate
    servicing_cost_monthly: float = 5.0  # $5/month servicing cost
    time_horizon_months: int = 24  # 2-year horizon
    
    # Churn probability conversion
    # Monthly churn hazard = annual_churn_rate / 12 (approximation)
    # Expected lifetime = 1 / monthly_churn_hazard
    use_predicted_churn_for_lifetime: bool = True
    
    # Sensitivity analysis ranges
    margin_range: tuple = (0.10, 0.50)
    discount_range: tuple = (0.05, 0.20)
    horizon_range: tuple = (12, 60)


@dataclass
class SegmentationConfig:
    """Customer value-risk segmentation configuration."""
    # Thresholds (can be percentile-based or absolute)
    clv_threshold_method: str = "median"  # "median", "percentile", "absolute"
    clv_percentile: float = 0.5  # 50th percentile = median
    clv_absolute_threshold: float = 1000.0
    
    churn_risk_threshold_method: str = "percentile"
    churn_risk_percentile: float = 0.7  # Top 30% = high risk
    churn_risk_absolute_threshold: float = 0.5
    
    # Segment labels
    segment_labels: Dict[str, str] = None
    
    def __post_init__(self):
        if self.segment_labels is None:
            self.segment_labels = {
                "high_value_high_risk": "HIGH VALUE + HIGH CHURN RISK",
                "high_value_low_risk": "HIGH VALUE + LOW CHURN RISK",
                "low_value_high_risk": "LOW VALUE + HIGH CHURN RISK",
                "low_value_low_risk": "LOW VALUE + LOW CHURN RISK"
            }


@dataclass
class RetentionConfig:
    """Retention intervention configuration."""
    # Intervention types with costs and assumed success probabilities
    interventions: Dict[str, Dict] = None
    
    # Default outreach capacity (customers per month)
    monthly_outreach_capacity: int = 100
    
    def __post_init__(self):
        if self.interventions is None:
            self.interventions = {
                "discount_10": {
                    "name": "10% Monthly Discount (12 months)",
                    "cost_monthly": 0.10,  # 10% of monthly charges
                    "duration_months": 12,
                    "success_probability": 0.30,
                    "description": "Offer 10% discount on monthly bill for 12 months"
                },
                "discount_20": {
                    "name": "20% Monthly Discount (12 months)",
                    "cost_monthly": 0.20,
                    "duration_months": 12,
                    "success_probability": 0.45,
                    "description": "Offer 20% discount on monthly bill for 12 months"
                },
                "loyalty_reward": {
                    "name": "Loyalty Reward ($50 one-time)",
                    "cost_monthly": 50.0 / 12,  # Amortized over 12 months
                    "duration_months": 12,
                    "success_probability": 0.25,
                    "description": "One-time $50 account credit"
                },
                "premium_support": {
                    "name": "Premium Support Upgrade",
                    "cost_monthly": 15.0,
                    "duration_months": 12,
                    "success_probability": 0.35,
                    "description": "Dedicated support line and priority handling"
                },
                "contract_upgrade": {
                    "name": "Contract Upgrade (Month-to-Month → 1 Year)",
                    "cost_monthly": -5.0,  # Negative cost = revenue increase
                    "duration_months": 12,
                    "success_probability": 0.40,
                    "description": "Incentivize annual contract with $5/month discount"
                },
                "service_improvement": {
                    "name": "Service Bundle Upgrade",
                    "cost_monthly": 10.0,
                    "duration_months": 12,
                    "success_probability": 0.20,
                    "description": "Free premium channels / speed upgrade"
                },
                "no_intervention": {
                    "name": "No Intervention",
                    "cost_monthly": 0.0,
                    "duration_months": 0,
                    "success_probability": 0.0,
                    "description": "No retention action taken"
                }
            }


@dataclass
class DashboardConfig:
    """Streamlit dashboard configuration."""
    page_title: str = "AI Customer CLV & Retention Predictor"
    page_icon: str = "📊"
    layout: str = "wide"
    initial_sidebar_state: str = "expanded"
    
    # Color scheme
    colors: Dict[str, str] = None
    
    def __post_init__(self):
        if self.colors is None:
            self.colors = {
                "primary": "#1f77b4",
                "secondary": "#ff7f0e",
                "success": "#2ca02c",
                "danger": "#d62728",
                "warning": "#ff7f0e",
                "info": "#17a2b8",
                "light": "#f8f9fa",
                "dark": "#343a40",
                "churn_high": "#d62728",
                "churn_low": "#2ca02c",
                "value_high": "#1f77b4",
                "value_low": "#9467bd"
            }


# Global configuration instances
DATA_CONFIG = DataConfig()
MODEL_CONFIG = ModelConfig()
CALIBRATION_CONFIG = CalibrationConfig()
CLV_CONFIG = CLVConfig()
SEGMENTATION_CONFIG = SegmentationConfig()
RETENTION_CONFIG = RetentionConfig()
DASHBOARD_CONFIG = DashboardConfig()


# Feature definitions for the Telco dataset
FEATURE_DEFINITIONS = {
    "customerID": "Unique customer identifier (NOT used for modeling)",
    "gender": "Customer gender (Male/Female)",
    "SeniorCitizen": "Whether customer is a senior citizen (0/1)",
    "Partner": "Whether customer has a partner (Yes/No)",
    "Dependents": "Whether customer has dependents (Yes/No)",
    "tenure": "Number of months the customer has stayed with the company",
    "PhoneService": "Whether customer has phone service (Yes/No)",
    "MultipleLines": "Whether customer has multiple lines (Yes/No/No phone service)",
    "InternetService": "Type of internet service (DSL/Fiber optic/No)",
    "OnlineSecurity": "Whether customer has online security (Yes/No/No internet service)",
    "OnlineBackup": "Whether customer has online backup (Yes/No/No internet service)",
    "DeviceProtection": "Whether customer has device protection (Yes/No/No internet service)",
    "TechSupport": "Whether customer has tech support (Yes/No/No internet service)",
    "StreamingTV": "Whether customer has streaming TV (Yes/No/No internet service)",
    "StreamingMovies": "Whether customer has streaming movies (Yes/No/No internet service)",
    "Contract": "Contract term (Month-to-month/One year/Two year)",
    "PaperlessBilling": "Whether customer has paperless billing (Yes/No)",
    "PaymentMethod": "Payment method (Electronic check/Mailed check/Bank transfer/Credit card)",
    "MonthlyCharges": "Monthly charges in dollars",
    "TotalCharges": "Total charges in dollars (may have missing values)",
    "Churn": "Target variable - whether customer churned (Yes/No)"
}

# Categorical and numerical feature lists
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]

NUMERICAL_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
]

# Features to drop
DROP_FEATURES = ["customerID"]

# Engineered feature definitions
ENGINEERED_FEATURES = {
    "avg_monthly_spending": "TotalCharges / max(tenure, 1) - average monthly spend",
    "tenure_group": "Categorical tenure buckets: New (0-12), Growing (13-24), Established (25-48), Loyal (49+)",
    "contract_risk": "Contract risk category: High (Month-to-month), Medium (One year), Low (Two year)",
    "payment_risk": "Payment method risk: High (Electronic check), Medium (Mailed check), Low (Bank transfer/Credit card)",
    "service_count": "Number of additional services subscribed (0-7)",
    "has_internet": "Binary: Has internet service (DSL/Fiber)",
    "has_phone": "Binary: Has phone service",
    "monthly_charges_per_service": "MonthlyCharges / max(service_count, 1)",
    "total_services": "Count of all active services",
    "is_senior": "Binary: Senior citizen flag",
    "charges_ratio": "MonthlyCharges / max(avg_monthly_spending, 1) - current vs historical spending"
}