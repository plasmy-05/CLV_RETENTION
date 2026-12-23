"""
Preprocessing pipeline module using scikit-learn ColumnTransformer and Pipeline.
Ensures leakage-safe preprocessing with proper train/test splitting.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
import joblib
import logging

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

from config import (
    DATA_CONFIG, CATEGORICAL_FEATURES, NUMERICAL_FEATURES, 
    DROP_FEATURES, PROCESSED_DATA_DIR, MODELS_DIR,
    ENGINEERED_FEATURES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer for feature engineering.
    Creates new features from existing columns.
    """
    
    def __init__(self):
        self.service_columns_ = [
            "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'FeatureEngineer':
        # Identify which service columns exist in the data
        self.service_columns_ = [c for c in self.service_columns_ if c in X.columns]
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        
        # 1. Average monthly spending
        if "TotalCharges" in X.columns and "tenure" in X.columns:
            X["avg_monthly_spending"] = np.where(
                X["tenure"] > 0,
                X["TotalCharges"] / X["tenure"],
                X["MonthlyCharges"]  # Fallback for tenure=0
            )
        else:
            X["avg_monthly_spending"] = X.get("MonthlyCharges", 0)
        
        # 2. Tenure groups
        if "tenure" in X.columns:
            X["tenure_group"] = pd.cut(
                X["tenure"],
                bins=[-1, 12, 24, 48, np.inf],
                labels=["New (0-12)", "Growing (13-24)", "Established (25-48)", "Loyal (49+)"]
            )
        
        # 3. Contract risk category
        if "Contract" in X.columns:
            contract_risk_map = {
                "Month-to-month": "High",
                "One year": "Medium",
                "Two year": "Low"
            }
            X["contract_risk"] = X["Contract"].map(contract_risk_map).fillna("Unknown")
        
        # 4. Payment method risk
        if "PaymentMethod" in X.columns:
            payment_risk_map = {
                "Electronic check": "High",
                "Mailed check": "Medium",
                "Bank transfer (automatic)": "Low",
                "Credit card (automatic)": "Low"
            }
            X["payment_risk"] = X["PaymentMethod"].map(payment_risk_map).fillna("Unknown")
        
        # 5. Service subscription count
        service_indicators = []
        for col in self.service_columns_:
            if col in X.columns:
                # Count services that are "Yes" (active)
                if col in ["PhoneService", "InternetService"]:
                    # Binary services
                    indicator = (X[col] == "Yes").astype(int)
                    if col == "InternetService":
                        indicator = (X[col] != "No").astype(int)
                else:
                    # Services with "No internet/phone service" option
                    indicator = (X[col] == "Yes").astype(int)
                service_indicators.append(indicator)
        
        if service_indicators:
            X["service_count"] = sum(service_indicators)
        else:
            X["service_count"] = 0
        
        # 6. Binary internet/phone flags
        if "InternetService" in X.columns:
            X["has_internet"] = (X["InternetService"] != "No").astype(int)
        if "PhoneService" in X.columns:
            X["has_phone"] = (X["PhoneService"] == "Yes").astype(int)
        
        # 7. Monthly charges per service
        if "MonthlyCharges" in X.columns and "service_count" in X.columns:
            X["monthly_charges_per_service"] = X["MonthlyCharges"] / np.maximum(X["service_count"], 1)
        
        # 8. Total services (alternative count)
        X["total_services"] = X["service_count"]
        
        # 9. Senior citizen flag (already binary, but ensure it's named consistently)
        if "SeniorCitizen" in X.columns:
            X["is_senior"] = X["SeniorCitizen"].astype(int)
        
        # 10. Charges ratio (current vs historical average)
        if "MonthlyCharges" in X.columns and "avg_monthly_spending" in X.columns:
            X["charges_ratio"] = X["MonthlyCharges"] / np.maximum(X["avg_monthly_spending"], 1)
        
        # 11. Tenure in years
        if "tenure" in X.columns:
            X["tenure_years"] = X["tenure"] / 12.0
        
        # 12. High value indicator (above median monthly charges)
        if "MonthlyCharges" in X.columns:
            median_charges = X["MonthlyCharges"].median()
            X["high_monthly_charges"] = (X["MonthlyCharges"] > median_charges).astype(int)
        
        logger.info(f"Feature engineering complete. Added {len([c for c in X.columns if c not in ['customerID', 'Churn']])} features")
        return X
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Return output feature names."""
        base_features = list(input_features) if input_features else []
        engineered = [
            "avg_monthly_spending", "tenure_group", "contract_risk", "payment_risk",
            "service_count", "has_internet", "has_phone", "monthly_charges_per_service",
            "total_services", "is_senior", "charges_ratio", "tenure_years", "high_monthly_charges"
        ]
        return base_features + engineered


def create_preprocessing_pipeline(
    categorical_features: List[str],
    numerical_features: List[str],
    add_engineered: bool = True
) -> ColumnTransformer:
    """
    Create the preprocessing ColumnTransformer.
    
    Args:
        categorical_features: List of categorical column names.
        numerical_features: List of numerical column names.
        add_engineered: Whether to include feature engineering step.
        
    Returns:
        Configured ColumnTransformer.
    """
    
    # Numerical preprocessing: impute + scale
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    # Categorical preprocessing: impute + one-hot encode
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Combine transformers
    transformers = [
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
    
    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",  # Drop any columns not specified (like customerID)
        verbose_feature_names_out=False
    )
    
    return preprocessor


def create_full_pipeline(
    categorical_features: List[str],
    numerical_features: List[str],
    model: Any,
    add_engineered: bool = True
) -> Pipeline:
    """
    Create a full pipeline including feature engineering, preprocessing, and model.
    
    Args:
        categorical_features: List of categorical column names.
        numerical_features: List of numerical column names.
        model: The estimator to use as the final step.
        add_engineered: Whether to include feature engineering.
        
    Returns:
        Complete Pipeline.
    """
    steps = []
    
    if add_engineered:
        steps.append(("feature_engineer", FeatureEngineer()))
    
    steps.append(("preprocessor", create_preprocessing_pipeline(
        categorical_features, numerical_features, add_engineered=False
    )))
    
    steps.append(("model", model))
    
    return Pipeline(steps=steps)


def split_data(
    df: pd.DataFrame,
    target_column: str = DATA_CONFIG.target_column,
    id_column: str = DATA_CONFIG.id_column,
    test_size: float = DATA_CONFIG.test_size,
    random_state: int = DATA_CONFIG.random_state,
    stratify: bool = DATA_CONFIG.stratify
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Split data into train/test sets with stratification.
    
    Returns:
        X_train, X_test, y_train, y_test, id_train, id_test
    """
    # Separate features, target, and ID
    X = df.drop(columns=[target_column, id_column], errors="ignore")
    y = df[target_column]
    ids = df[id_column] if id_column in df.columns else pd.Series(range(len(df)), index=df.index)
    
    # Stratified split
    stratify_param = y if stratify else None
    
    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X, y, ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
    
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    logger.info(f"Train target distribution: {y_train.value_counts().to_dict()}")
    logger.info(f"Test target distribution: {y_test.value_counts().to_dict()}")
    
    return X_train, X_test, y_train, y_test, ids_train, ids_test


def identify_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Automatically identify categorical and numerical features from DataFrame.
    Excludes target and ID columns.
    
    Args:
        df: Input DataFrame.
        
    Returns:
        Tuple of (categorical_features, numerical_features)
    """
    exclude_cols = [DATA_CONFIG.target_column, DATA_CONFIG.id_column] + DROP_FEATURES
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    
    # Identify types
    categorical = []
    numerical = []
    
    for col in feature_cols:
        if df[col].dtype in ['object', 'category']:
            categorical.append(col)
        elif df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            # Check if it's actually categorical (low cardinality)
            if df[col].nunique() <= 10 and col not in ["tenure", "MonthlyCharges", "TotalCharges"]:
                categorical.append(col)
            else:
                numerical.append(col)
        else:
            categorical.append(col)
    
    logger.info(f"Identified {len(categorical)} categorical and {len(numerical)} numerical features")
    return categorical, numerical


def save_preprocessor(preprocessor: ColumnTransformer, filepath) -> Path:
    """Save the fitted preprocessor to disk."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, filepath)
    logger.info(f"Preprocessor saved to {filepath}")
    return filepath


def load_preprocessor(filepath: Path) -> ColumnTransformer:
    """Load a fitted preprocessor from disk."""
    preprocessor = joblib.load(filepath)
    logger.info(f"Preprocessor loaded from {filepath}")
    return preprocessor


def apply_preprocessing(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Apply fitted preprocessor to train and test data.
    
    Returns:
        X_train_transformed, X_test_transformed, feature_names
    """
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # Get feature names
    try:
        feature_names = preprocessor.get_feature_names_out()
    except:
        feature_names = [f"feature_{i}" for i in range(X_train_transformed.shape[1])]
    
    logger.info(f"Transformed train shape: {X_train_transformed.shape}")
    logger.info(f"Transformed test shape: {X_test_transformed.shape}")
    logger.info(f"Number of features: {len(feature_names)}")
    
    return X_train_transformed, X_test_transformed, feature_names


class PreprocessingPipeline:
    """
    High-level preprocessing pipeline that handles the complete workflow:
    load -> feature engineering -> split -> fit preprocessor -> transform.
    """
    
    def __init__(self, config: DATA_CONFIG = DATA_CONFIG):
        self.config = config
        self.preprocessor: Optional[ColumnTransformer] = None
        self.feature_names: Optional[List[str]] = None
        self.categorical_features: List[str] = []
        self.numerical_features: List[str] = []
        self.is_fitted: bool = False
    
    def fit(self, df: pd.DataFrame) -> 'PreprocessingPipeline':
        """
        Fit the preprocessing pipeline on training data.
        
        Args:
            df: Full dataset (will be split internally).
            
        Returns:
            Self for chaining.
        """
        # Split data first (leakage-safe)
        X_train, X_test, y_train, y_test, _, _ = split_data(df)
        
        # Identify feature types from training data only
        self.categorical_features, self.numerical_features = identify_feature_types(X_train)
        
        # Create and fit preprocessor on training data only
        self.preprocessor = create_preprocessing_pipeline(
            self.categorical_features, self.numerical_features
        )
        
        # Fit on training data
        self.preprocessor.fit(X_train)
        
        # Get feature names
        try:
            self.feature_names = self.preprocessor.get_feature_names_out().tolist()
        except:
            self.feature_names = [f"feature_{i}" for i in range(len(self.categorical_features) + len(self.numerical_features))]
        
        self.is_fitted = True
        logger.info("Preprocessing pipeline fitted successfully")
        
        return self
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series]:
        """
        Transform data using fitted preprocessor.
        
        Args:
            df: DataFrame to transform.
            
        Returns:
            Tuple of (transformed_features, target)
        """
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Call fit() first.")
        
        X = df.drop(columns=[self.config.target_column, self.config.id_column], errors="ignore")
        y = df[self.config.target_column] if self.config.target_column in df.columns else None
        
        X_transformed = self.preprocessor.transform(X)
        return X_transformed, y
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series, np.ndarray, pd.Series]:
        """
        Fit on full dataset (with internal split) and return transformed train/test.
        
        Returns:
            X_train, y_train, X_test, y_test
        """
        # Split first
        X_train, X_test, y_train, y_test, _, _ = split_data(df)
        
        # Fit on train
        self.fit(pd.concat([X_train, y_train], axis=1))
        
        # Transform both
        X_train_trans, _ = self.transform(pd.concat([X_train, y_train], axis=1))
        X_test_trans, _ = self.transform(pd.concat([X_test, y_test], axis=1))
        
        return X_train_trans, y_train, X_test_trans, y_test
    
    def save(self, filepath: Path) -> Path:
        """Save the fitted pipeline."""
        if not self.is_fitted:
            raise ValueError("Pipeline not fitted. Nothing to save.")
        return save_preprocessor(self.preprocessor, filepath)
    
    @classmethod
    def load(cls, filepath: Path) -> 'PreprocessingPipeline':
        """Load a fitted pipeline."""
        pipeline = cls()
        pipeline.preprocessor = load_preprocessor(filepath)
        pipeline.is_fitted = True
        try:
            pipeline.feature_names = pipeline.preprocessor.get_feature_names_out().tolist()
        except:
            pass
        return pipeline


def prepare_data_for_modeling(
    df: pd.DataFrame,
    save_preprocessor_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Complete data preparation workflow for modeling.
    
    Args:
        df: Raw dataset.
        save_preprocessor_path: Optional path to save fitted preprocessor.
        
    Returns:
        Dictionary with all prepared data and metadata.
    """
    logger.info("Starting complete data preparation workflow...")
    
    # Split data (leakage-safe)
    X_train, X_test, y_train, y_test, ids_train, ids_test = split_data(df)
    
    # Identify feature types from training data only
    cat_features, num_features = identify_feature_types(X_train)
    
    # Create preprocessor
    preprocessor = create_preprocessing_pipeline(cat_features, num_features)
    
    # Fit on training data only
    preprocessor.fit(X_train)
    
    # Transform both sets
    X_train_trans, X_test_trans, feature_names = apply_preprocessing(
        preprocessor, X_train, X_test
    )
    
    # Save preprocessor if requested
    if save_preprocessor_path:
        save_preprocessor(preprocessor, save_preprocessor_path)
    
    result = {
        "X_train": X_train_trans,
        "X_test": X_test_trans,
        "y_train": y_train,
        "y_test": y_test,
        "ids_train": ids_train,
        "ids_test": ids_test,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "categorical_features": cat_features,
        "numerical_features": num_features,
        "X_train_raw": X_train,
        "X_test_raw": X_test
    }
    
    logger.info("Data preparation complete")
    return result


if __name__ == "__main__":
    # Test with sample data
    from src.data_loader import DataLoader
    
    try:
        loader = DataLoader()
        df = loader.load_data()
        df = loader.preprocess_initial()
        
        # Test preprocessing pipeline
        prep = PreprocessingPipeline()
        prep.fit(df)
        X_train, y_train, X_test, y_test = prep.fit_transform(df)
        print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
        print(f"Features: {len(prep.feature_names)}")
        
    except FileNotFoundError:
        print("Data not found. Skipping test.")