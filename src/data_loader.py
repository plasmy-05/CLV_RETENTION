"""
Data loading and initial inspection module for the Telco Customer Churn dataset.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import logging

from config import (
    DEFAULT_DATA_PATH, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    DATA_CONFIG, FEATURE_DEFINITIONS, CATEGORICAL_FEATURES, 
    NUMERICAL_FEATURES, DROP_FEATURES
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles loading, validation, and initial inspection of the Telco Churn dataset."""
    
    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = data_path or DEFAULT_DATA_PATH
        self.raw_data: Optional[pd.DataFrame] = None
        self.processed_data: Optional[pd.DataFrame] = None
        
    def load_data(self, filepath: Optional[Path] = None) -> pd.DataFrame:
        """
        Load the Telco Customer Churn dataset from CSV.
        
        Args:
            filepath: Optional path to CSV file. Uses default if not provided.
            
        Returns:
            Loaded DataFrame
            
        Raises:
            FileNotFoundError: If the data file doesn't exist.
            ValueError: If the data is empty or malformed.
        """
        path = filepath or self.data_path
        
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found at {path}. "
                f"Please download the Telco Customer Churn dataset from Kaggle "
                f"and place it at {RAW_DATA_DIR / 'telco_customer_churn.csv'}"
            )
        
        logger.info(f"Loading data from {path}")
        self.raw_data = pd.read_csv(path)
        logger.info(f"Data loaded: {self.raw_data.shape[0]} rows, {self.raw_data.shape[1]} columns")
        
        return self.raw_data
    
    def inspect_data(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Perform comprehensive data inspection.
        
        Args:
            df: DataFrame to inspect. Uses raw_data if not provided.
            
        Returns:
            Dictionary with inspection results.
        """
        data = df if df is not None else self.raw_data
        if data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        inspection = {
            "shape": data.shape,
            "columns": list(data.columns),
            "dtypes": data.dtypes.to_dict(),
            "memory_usage_mb": data.memory_usage(deep=True).sum() / 1024**2,
            "missing_values": data.isnull().sum().to_dict(),
            "missing_percentage": (data.isnull().sum() / len(data) * 100).to_dict(),
            "duplicate_rows": data.duplicated().sum(),
            "target_distribution": None,
            "numerical_summary": None,
            "categorical_summary": {},
            "feature_definitions": FEATURE_DEFINITIONS
        }
        
        # Target distribution
        if DATA_CONFIG.target_column in data.columns:
            target_counts = data[DATA_CONFIG.target_column].value_counts()
            inspection["target_distribution"] = {
                "counts": target_counts.to_dict(),
                "percentages": (target_counts / len(data) * 100).to_dict(),
                "class_balance_ratio": target_counts.min() / target_counts.max() if target_counts.max() > 0 else 0
            }
        
        # Numerical summary
        num_cols = data.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            inspection["numerical_summary"] = data[num_cols].describe().to_dict()
        
        # Categorical summary
        cat_cols = data.select_dtypes(include=['object']).columns
        for col in cat_cols:
            unique_count = data[col].nunique()
            if unique_count <= 20:  # Only show value counts for low-cardinality columns
                inspection["categorical_summary"][col] = {
                    "unique_count": unique_count,
                    "value_counts": data[col].value_counts().to_dict(),
                    "top_value_pct": (data[col].value_counts().iloc[0] / len(data) * 100) if unique_count > 0 else 0
                }
            else:
                inspection["categorical_summary"][col] = {
                    "unique_count": unique_count,
                    "sample_values": data[col].unique()[:10].tolist()
                }
        
        return inspection
    
    def validate_data(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Validate data quality and identify issues.
        
        Args:
            df: DataFrame to validate.
            
        Returns:
            Dictionary with validation results and issues found.
        """
        data = df if df is not None else self.raw_data
        if data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        issues = {
            "critical": [],
            "warnings": [],
            "info": []
        }
        
        # Check for required columns
        required_cols = [DATA_CONFIG.target_column, DATA_CONFIG.id_column] + CATEGORICAL_FEATURES + NUMERICAL_FEATURES
        missing_cols = [c for c in required_cols if c not in data.columns]
        if missing_cols:
            issues["critical"].append(f"Missing required columns: {missing_cols}")
        
        # Check target column
        if DATA_CONFIG.target_column in data.columns:
            unique_targets = data[DATA_CONFIG.target_column].unique()
            expected = [DATA_CONFIG.positive_class, "No"]
            unexpected = [t for t in unique_targets if t not in expected]
            if unexpected:
                issues["warnings"].append(f"Unexpected target values: {unexpected}")
        
        # Check ID column uniqueness
        if DATA_CONFIG.id_column in data.columns:
            dup_ids = data[DATA_CONFIG.id_column].duplicated().sum()
            if dup_ids > 0:
                issues["critical"].append(f"Duplicate {DATA_CONFIG.id_column} values: {dup_ids}")
        
        # Check TotalCharges - should be numeric but often has spaces
        if "TotalCharges" in data.columns:
            non_numeric = pd.to_numeric(data["TotalCharges"], errors="coerce").isnull().sum()
            if non_numeric > 0:
                issues["warnings"].append(f"TotalCharges has {non_numeric} non-numeric values (likely spaces)")
        
        # Check for negative values in numerical features that shouldn't be negative
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
            if col in data.columns:
                neg_count = (pd.to_numeric(data[col], errors="coerce") < 0).sum()
                if neg_count > 0:
                    issues["warnings"].append(f"{col} has {neg_count} negative values")
        
        # Check tenure = 0 with TotalCharges > 0 (possible data inconsistency)
        if "tenure" in data.columns and "TotalCharges" in data.columns:
            tenure_zero = data["tenure"] == 0
            charges_positive = pd.to_numeric(data["TotalCharges"], errors="coerce") > 0
            inconsistent = (tenure_zero & charges_positive).sum()
            if inconsistent > 0:
                issues["warnings"].append(f"{inconsistent} customers have tenure=0 but TotalCharges>0")
        
        # Class imbalance check
        if DATA_CONFIG.target_column in data.columns:
            target_dist = data[DATA_CONFIG.target_column].value_counts()
            minority_pct = target_dist.min() / target_dist.sum() * 100
            if minority_pct < 10:
                issues["warnings"].append(f"Severe class imbalance: minority class is only {minority_pct:.1f}%")
            elif minority_pct < 20:
                issues["info"].append(f"Moderate class imbalance: minority class is {minority_pct:.1f}%")
        
        # Log issues
        for level, msgs in issues.items():
            for msg in msgs:
                getattr(logger, level if level != "critical" else "error")(msg)
        
        return issues
    
    def clean_total_charges(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean TotalCharges column - convert to numeric, handle missing/invalid values.
        
        Args:
            df: Input DataFrame.
            
        Returns:
            DataFrame with cleaned TotalCharges.
        """
        df = df.copy()
        
        # Convert to numeric, coercing errors to NaN
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        
        # For customers with tenure=0, TotalCharges should be 0
        tenure_zero_mask = df["tenure"] == 0
        df.loc[tenure_zero_mask, "TotalCharges"] = df.loc[tenure_zero_mask, "TotalCharges"].fillna(0)
        
        # For remaining NaN, impute with MonthlyCharges * tenure (approximation)
        # But only if MonthlyCharges and tenure are available
        nan_mask = df["TotalCharges"].isnull()
        if nan_mask.any():
            # Impute based on MonthlyCharges * tenure
            imputed = df.loc[nan_mask, "MonthlyCharges"] * df.loc[nan_mask, "tenure"]
            df.loc[nan_mask, "TotalCharges"] = imputed
            
            # If still NaN (missing MonthlyCharges or tenure), use median
            still_nan = df["TotalCharges"].isnull()
            if still_nan.any():
                median_charges = df["TotalCharges"].median()
                df.loc[still_nan, "TotalCharges"] = median_charges
                logger.warning(f"Imputed {still_nan.sum()} TotalCharges with median: {median_charges:.2f}")
        
        logger.info(f"TotalCharges cleaned. Range: {df['TotalCharges'].min():.2f} - {df['TotalCharges'].max():.2f}")
        return df
    
    def preprocess_initial(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Perform initial preprocessing: clean TotalCharges, handle basic issues.
        
        Args:
            df: Input DataFrame. Uses raw_data if not provided.
            
        Returns:
            Preprocessed DataFrame.
        """
        data = df if df is not None else self.raw_data
        if data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        logger.info("Starting initial preprocessing...")
        processed = data.copy()
        
        # Clean TotalCharges
        processed = self.clean_total_charges(processed)
        
        # Ensure target is binary
        if DATA_CONFIG.target_column in processed.columns:
            processed[DATA_CONFIG.target_column] = (
                processed[DATA_CONFIG.target_column] == DATA_CONFIG.positive_class
            ).astype(int)
        
        # Convert SeniorCitizen to int if it's object
        if "SeniorCitizen" in processed.columns:
            processed["SeniorCitizen"] = pd.to_numeric(processed["SeniorCitizen"], errors="coerce").astype(int)
        
        # Strip whitespace from string columns
        str_cols = processed.select_dtypes(include=['object']).columns
        for col in str_cols:
            processed[col] = processed[col].str.strip()
        
        # Handle "No internet service" and "No phone service" consistently
        # These are valid categories, not missing values
        service_cols = ["MultipleLines", "OnlineSecurity", "OnlineBackup", 
                       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        for col in service_cols:
            if col in processed.columns:
                # Ensure consistent naming
                processed[col] = processed[col].replace({
                    "No internet service": "No internet service",
                    "No phone service": "No phone service"
                })
        
        self.processed_data = processed
        logger.info(f"Initial preprocessing complete. Shape: {processed.shape}")
        
        return processed
    
    def save_processed(self, df: Optional[pd.DataFrame] = None, 
                      filename: str = "telco_processed.csv") -> Path:
        """
        Save processed data to CSV.
        
        Args:
            df: DataFrame to save. Uses processed_data if not provided.
            filename: Output filename.
            
        Returns:
            Path to saved file.
        """
        data = df if df is not None else self.processed_data
        if data is None:
            raise ValueError("No processed data available.")
        
        output_path = PROCESSED_DATA_DIR / filename
        data.to_csv(output_path, index=False)
        logger.info(f"Processed data saved to {output_path}")
        return output_path
    
    def get_feature_lists(self, df: Optional[pd.DataFrame] = None) -> Dict[str, list]:
        """
        Get lists of feature types for the dataset.
        
        Args:
            df: DataFrame to analyze.
            
        Returns:
            Dictionary with feature lists.
        """
        data = df if df is not None else self.processed_data
        if data is None:
            data = self.raw_data
        if data is None:
            raise ValueError("No data available.")
        
        # Identify feature types from data
        categorical = [c for c in CATEGORICAL_FEATURES if c in data.columns]
        numerical = [c for c in NUMERICAL_FEATURES if c in data.columns]
        
        # Target and ID
        target = DATA_CONFIG.target_column if DATA_CONFIG.target_column in data.columns else None
        id_col = DATA_CONFIG.id_column if DATA_CONFIG.id_column in data.columns else None
        
        # Features for modeling (exclude target and ID)
        feature_cols = [c for c in data.columns if c not in [target, id_col] + DROP_FEATURES]
        
        return {
            "categorical": categorical,
            "numerical": numerical,
            "target": target,
            "id_column": id_col,
            "features": feature_cols,
            "drop_features": [c for c in DROP_FEATURES if c in data.columns]
        }


def load_and_inspect(data_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convenience function to load data and run full inspection.
    
    Args:
        data_path: Optional path to data file.
        
    Returns:
        Tuple of (DataFrame, inspection_results)
    """
    loader = DataLoader(data_path)
    df = loader.load_data()
    inspection = loader.inspect_data()
    validation = loader.validate_data()
    inspection["validation"] = validation
    return df, inspection


if __name__ == "__main__":
    # Test loading if data exists
    try:
        loader = DataLoader()
        df = loader.load_data()
        print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
        inspection = loader.inspect_data()
        print(f"Target distribution: {inspection['target_distribution']}")
        print(f"Validation issues: {inspection['validation']}")
    except FileNotFoundError as e:
        print(f"Data not found: {e}")
        print("Please download the Telco Customer Churn dataset from Kaggle")
        print(f"and place it at {DEFAULT_DATA_PATH}")