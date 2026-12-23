"""
Advanced feature engineering module for the Telco Customer Churn dataset.
Creates meaningful features for churn prediction and CLV estimation.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging

from config import ENGINEERED_FEATURES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedFeatureEngineer:
    """
    Advanced feature engineering with domain-specific transformations.
    """
    
    def __init__(self):
        self.service_columns = [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        self.fitted_stats = {}
    
    def fit(self, X: pd.DataFrame) -> 'AdvancedFeatureEngineer':
        """Learn statistics from training data for consistent transformation."""
        # Store median values for imputation
        self.fitted_stats['monthly_charges_median'] = X['MonthlyCharges'].median()
        self.fitted_stats['total_charges_median'] = X['TotalCharges'].median()
        self.fitted_stats['tenure_median'] = X['tenure'].median()
        
        # Service columns present
        self.service_columns = [c for c in self.service_columns if c in X.columns]
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature engineering transformations."""
        X = X.copy()
        
        # 1. Customer Value Features
        X = self._create_value_features(X)
        
        # 2. Tenure and Lifecycle Features
        X = self._create_tenure_features(X)
        
        # 3. Contract and Commitment Features
        X = self._create_contract_features(X)
        
        # 4. Payment Behavior Features
        X = self._create_payment_features(X)
        
        # 5. Service Portfolio Features
        X = self._create_service_features(X)
        
        # 6. Engagement and Usage Features
        X = self._create_engagement_features(X)
        
        # 7. Risk Indicators
        X = self._create_risk_features(X)
        
        # 8. Interaction Features
        X = self._create_interaction_features(X)
        
        logger.info(f"Advanced feature engineering complete. Shape: {X.shape}")
        return X
    
    def _create_value_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create customer value-related features."""
        # Average monthly spending (historical)
        if "TotalCharges" in X.columns and "tenure" in X.columns:
            X["avg_monthly_spending"] = np.where(
                X["tenure"] > 0,
                X["TotalCharges"] / X["tenure"],
                X.get("MonthlyCharges", self.fitted_stats.get('monthly_charges_median', 0))
            )
        else:
            X["avg_monthly_spending"] = X.get("MonthlyCharges", 0)
        
        # Spending trend (current vs historical)
        if "MonthlyCharges" in X.columns and "avg_monthly_spending" in X.columns:
            X["spending_trend"] = X["MonthlyCharges"] / np.maximum(X["avg_monthly_spending"], 1)
            X["spending_increase"] = (X["spending_trend"] > 1.1).astype(int)
            X["spending_decrease"] = (X["spending_trend"] < 0.9).astype(int)
        
        # Total value delivered
        if "TotalCharges" in X.columns:
            X["total_value_delivered"] = X["TotalCharges"]
        
        # Monthly charges percentile (relative to population)
        if "MonthlyCharges" in X.columns:
            X["monthly_charges_pctile"] = X["MonthlyCharges"].rank(pct=True)
        
        return X
    
    def _create_tenure_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create tenure and lifecycle features."""
        if "tenure" not in X.columns:
            return X
        
        # Tenure groups
        X["tenure_group"] = pd.cut(
            X["tenure"],
            bins=[-1, 6, 12, 24, 48, 72, np.inf],
            labels=["Very New (0-6)", "New (7-12)", "Growing (13-24)", 
                   "Established (25-48)", "Loyal (49-72)", "Very Loyal (73+)"]
        )
        
        # Tenure in years
        X["tenure_years"] = X["tenure"] / 12.0
        
        # Early tenure flag (high churn risk period)
        X["early_tenure"] = (X["tenure"] <= 12).astype(int)
        
        # Tenure milestones
        X["tenure_1yr"] = (X["tenure"] >= 12).astype(int)
        X["tenure_2yr"] = (X["tenure"] >= 24).astype(int)
        X["tenure_3yr"] = (X["tenure"] >= 36).astype(int)
        
        # Log tenure (for non-linear relationships)
        X["log_tenure"] = np.log1p(X["tenure"])
        
        # Tenure * MonthlyCharges interaction (lifetime value proxy)
        if "MonthlyCharges" in X.columns:
            X["tenure_x_monthly"] = X["tenure"] * X["MonthlyCharges"]
        
        return X
    
    def _create_contract_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create contract and commitment features."""
        if "Contract" not in X.columns:
            return X
        
        # Contract risk (already defined but enhanced)
        contract_risk_map = {
            "Month-to-month": 3,  # Highest risk
            "One year": 2,        # Medium risk
            "Two year": 1         # Lowest risk
        }
        X["contract_risk_score"] = X["Contract"].map(contract_risk_map).fillna(2)
        
        # Contract type dummies
        X["contract_monthly"] = (X["Contract"] == "Month-to-month").astype(int)
        X["contract_1yr"] = (X["Contract"] == "One year").astype(int)
        X["contract_2yr"] = (X["Contract"] == "Two year").astype(int)
        
        # Commitment level
        X["commitment_level"] = X["contract_risk_score"].map({3: "Low", 2: "Medium", 1: "High"})
        
        # Contract * tenure interaction
        if "tenure" in X.columns:
            X["contract_tenure_interaction"] = X["contract_risk_score"] * np.log1p(X["tenure"])
        
        return X
    
    def _create_payment_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create payment behavior features."""
        if "PaymentMethod" not in X.columns:
            return X
        
        # Payment risk scoring
        payment_risk_map = {
            "Electronic check": 3,      # Highest risk (manual, easy to miss)
            "Mailed check": 2,          # Medium risk
            "Bank transfer (automatic)": 1,  # Low risk (automatic)
            "Credit card (automatic)": 1     # Low risk (automatic)
        }
        X["payment_risk_score"] = X["PaymentMethod"].map(payment_risk_map).fillna(2)
        
        # Automatic payment flag
        auto_methods = ["Bank transfer (automatic)", "Credit card (automatic)"]
        X["auto_payment"] = X["PaymentMethod"].isin(auto_methods).astype(int)
        
        # Paperless billing interaction
        if "PaperlessBilling" in X.columns:
            X["paperless_auto"] = (
                (X["PaperlessBilling"] == "Yes") & X["auto_payment"].astype(bool)
            ).astype(int)
        
        # High risk payment + month-to-month contract = very high risk
        if "Contract" in X.columns:
            X["high_risk_payment_contract"] = (
                (X["payment_risk_score"] == 3) & (X["Contract"] == "Month-to-month")
            ).astype(int)
        
        return X
    
    def _create_service_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create service portfolio features."""
        # Count active services
        service_count = 0
        service_flags = {}
        
        for col in self.service_columns:
            if col in X.columns:
                if col == "PhoneService":
                    flag = (X[col] == "Yes").astype(int)
                elif col == "InternetService":
                    flag = (X[col] != "No").astype(int)
                else:
                    # Optional services
                    flag = (X[col] == "Yes").astype(int)
                
                service_flags[f"has_{col.lower()}"] = flag
                service_count += flag
        
        X["service_count"] = service_count
        
        # Individual service flags
        for name, flag in service_flags.items():
            X[name] = flag
        
        # Service bundles
        if "has_internetservice" in X.columns and "has_phoneservice" in X.columns:
            X["bundle_phone_internet"] = (X["has_internetservice"] & X["has_phoneservice"]).astype(int)
        
        # Security services bundle
        security_services = ["has_onlinesecurity", "has_onlinebackup", "has_deviceprotection", "has_techsupport"]
        security_count = sum([X[s] for s in security_services if s in X.columns])
        X["security_service_count"] = security_count
        X["has_security_bundle"] = (security_count >= 2).astype(int)
        
        # Entertainment services
        entertainment_services = ["has_streamingtv", "has_streamingmovies"]
        entertainment_count = sum([X[s] for s in entertainment_services if s in X.columns])
        X["entertainment_service_count"] = entertainment_count
        
        # Service richness (services per dollar)
        if "MonthlyCharges" in X.columns:
            X["services_per_dollar"] = X["service_count"] / np.maximum(X["MonthlyCharges"], 1)
        
        # Internet type
        if "InternetService" in X.columns:
            X["has_fiber"] = (X["InternetService"] == "Fiber optic").astype(int)
            X["has_dsl"] = (X["InternetService"] == "DSL").astype(int)
            X["no_internet"] = (X["InternetService"] == "No").astype(int)
        
        return X
    
    def _create_engagement_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create engagement and usage proxy features."""
        # Senior citizen engagement
        if "SeniorCitizen" in X.columns:
            X["is_senior"] = X["SeniorCitizen"].astype(int)
            # Seniors with tech support might be more engaged
            if "has_techsupport" in X.columns:
                X["senior_with_support"] = (X["is_senior"] & X["has_techsupport"]).astype(int)
        
        # Family engagement
        if "Partner" in X.columns and "Dependents" in X.columns:
            X["has_family"] = ((X["Partner"] == "Yes") | (X["Dependents"] == "Yes")).astype(int)
            X["family_size_proxy"] = (
                (X["Partner"] == "Yes").astype(int) + (X["Dependents"] == "Yes").astype(int)
            )
        
        # Gender (may have predictive power)
        if "gender" in X.columns:
            X["is_female"] = (X["gender"] == "Female").astype(int)
        
        return X
    
    def _create_risk_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create composite risk indicators."""
        risk_factors = []
        
        # Contract risk
        if "contract_risk_score" in X.columns:
            risk_factors.append(X["contract_risk_score"])
        
        # Payment risk
        if "payment_risk_score" in X.columns:
            risk_factors.append(X["payment_risk_score"])
        
        # Early tenure risk
        if "early_tenure" in X.columns:
            risk_factors.append(X["early_tenure"] * 2)  # Weight early tenure higher
        
        # High charges risk
        if "monthly_charges_pctile" in X.columns:
            risk_factors.append((X["monthly_charges_pctile"] > 0.75).astype(int) * 2)
        
        # Low service count risk
        if "service_count" in X.columns:
            risk_factors.append((X["service_count"] <= 1).astype(int))
        
        # No auto payment risk
        if "auto_payment" in X.columns:
            risk_factors.append((~X["auto_payment"].astype(bool)).astype(int))
        
        # Paperless billing without auto pay (forgetful)
        if "PaperlessBilling" in X.columns and "auto_payment" in X.columns:
            risk_factors.append(
                ((X["PaperlessBilling"] == "Yes") & (~X["auto_payment"].astype(bool))).astype(int)
            )
        
        if risk_factors:
            X["composite_risk_score"] = sum(risk_factors)
            X["high_risk_flag"] = (X["composite_risk_score"] >= X["composite_risk_score"].quantile(0.7)).astype(int)
        
        return X
    
    def _create_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create meaningful interaction features."""
        # Tenure * Contract interaction
        if "tenure" in X.columns and "contract_risk_score" in X.columns:
            X["tenure_contract_risk"] = X["tenure"] / np.maximum(X["contract_risk_score"], 1)
        
        # Monthly charges * tenure (lifetime revenue proxy)
        if "MonthlyCharges" in X.columns and "tenure" in X.columns:
            X["lifetime_revenue_proxy"] = X["MonthlyCharges"] * X["tenure"]
        
        # Service count * contract (engagement * commitment)
        if "service_count" in X.columns and "contract_risk_score" in X.columns:
            X["service_contract_interaction"] = X["service_count"] / np.maximum(X["contract_risk_score"], 1)
        
        # Senior * high charges
        if "is_senior" in X.columns and "monthly_charges_pctile" in X.columns:
            X["senior_high_charges"] = X["is_senior"] * (X["monthly_charges_pctile"] > 0.75).astype(int)
        
        return X
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return descriptions of all engineered features."""
        descriptions = ENGINEERED_FEATURES.copy()
        descriptions.update({
            "spending_trend": "Ratio of current monthly charges to historical average",
            "spending_increase": "Flag: current charges > 110% of historical average",
            "spending_decrease": "Flag: current charges < 90% of historical average",
            "total_value_delivered": "Total charges paid to date",
            "monthly_charges_pctile": "Percentile rank of monthly charges",
            "tenure_years": "Tenure in years",
            "early_tenure": "Flag: tenure <= 12 months (high churn risk period)",
            "tenure_1yr": "Flag: tenure >= 12 months",
            "tenure_2yr": "Flag: tenure >= 24 months",
            "tenure_3yr": "Flag: tenure >= 36 months",
            "log_tenure": "Log(1 + tenure) for non-linear effects",
            "tenure_x_monthly": "Tenure * MonthlyCharges (lifetime value proxy)",
            "contract_risk_score": "Numeric risk score: 3=Month-to-month, 2=One year, 1=Two year",
            "commitment_level": "Categorical: Low/Medium/High commitment",
            "contract_tenure_interaction": "Contract risk * log(tenure)",
            "payment_risk_score": "Numeric risk score: 3=Electronic check, 2=Mailed check, 1=Auto pay",
            "auto_payment": "Flag: uses automatic payment method",
            "paperless_auto": "Flag: paperless billing + auto payment",
            "high_risk_payment_contract": "Flag: electronic check + month-to-month contract",
            "bundle_phone_internet": "Flag: has both phone and internet",
            "security_service_count": "Number of security services (0-4)",
            "has_security_bundle": "Flag: has 2+ security services",
            "entertainment_service_count": "Number of entertainment services (0-2)",
            "services_per_dollar": "Service count / MonthlyCharges",
            "has_fiber": "Flag: Fiber optic internet",
            "has_dsl": "Flag: DSL internet",
            "no_internet": "Flag: No internet service",
            "is_senior": "Flag: Senior citizen",
            "senior_with_support": "Flag: Senior with tech support",
            "has_family": "Flag: Has partner or dependents",
            "family_size_proxy": "Partner + Dependents count (0-2)",
            "is_female": "Flag: Female gender",
            "composite_risk_score": "Sum of weighted risk factors",
            "high_risk_flag": "Flag: composite risk score in top 30%",
            "tenure_contract_risk": "Tenure / contract risk score",
            "lifetime_revenue_proxy": "MonthlyCharges * tenure",
            "service_contract_interaction": "Service count / contract risk score",
            "senior_high_charges": "Flag: Senior with high monthly charges (top 25%)"
        })
        return descriptions


def engineer_features(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Convenience function to apply advanced feature engineering.
    
    Args:
        df: Input DataFrame.
        fit: Whether to fit the engineer (True for training, False for inference).
        
    Returns:
        DataFrame with engineered features.
    """
    engineer = AdvancedFeatureEngineer()
    if fit:
        engineer.fit(df)
    return engineer.transform(df)


def get_engineered_feature_list() -> List[str]:
    """Return list of all engineered feature names."""
    engineer = AdvancedFeatureEngineer()
    # Create dummy data to see all possible features
    dummy = pd.DataFrame({
        'customerID': ['1'], 'gender': ['Male'], 'SeniorCitizen': [0],
        'Partner': ['Yes'], 'Dependents': ['No'], 'tenure': [12],
        'PhoneService': ['Yes'], 'MultipleLines': ['No'],
        'InternetService': ['DSL'], 'OnlineSecurity': ['Yes'],
        'OnlineBackup': ['No'], 'DeviceProtection': ['No'],
        'TechSupport': ['No'], 'StreamingTV': ['No'],
        'StreamingMovies': ['No'], 'Contract': ['Month-to-month'],
        'PaperlessBilling': ['Yes'], 'PaymentMethod': ['Electronic check'],
        'MonthlyCharges': [50.0], 'TotalCharges': [600.0], 'Churn': [0]
    })
    engineered = engineer.fit_transform(dummy)
    return [c for c in engineered.columns if c not in dummy.columns]


if __name__ == "__main__":
    # Test feature engineering
    from src.data_loader import DataLoader
    
    try:
        loader = DataLoader()
        df = loader.load_data()
        df = loader.preprocess_initial()
        
        engineered = engineer_features(df)
        print(f"Original columns: {len(df.columns)}")
        print(f"Engineered columns: {len(engineered.columns)}")
        print(f"New features: {[c for c in engineered.columns if c not in df.columns]}")
        
    except FileNotFoundError:
        print("Data not found. Skipping test.")