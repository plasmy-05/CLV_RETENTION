"""
Unit tests for preprocessing pipeline.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.preprocessing import (
    PreprocessingPipeline, create_preprocessing_pipeline,
    identify_feature_types, split_data, FeatureEngineer
)
from config import DATA_CONFIG, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


class TestPreprocessing:
    """Test preprocessing functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample Telco-like data."""
        np.random.seed(42)
        n = 1000
        
        data = {
            'customerID': [f'CUST_{i:04d}' for i in range(n)],
            'gender': np.random.choice(['Male', 'Female'], n),
            'SeniorCitizen': np.random.choice([0, 1], n, p=[0.8, 0.2]),
            'Partner': np.random.choice(['Yes', 'No'], n),
            'Dependents': np.random.choice(['Yes', 'No'], n),
            'tenure': np.random.randint(0, 72, n),
            'PhoneService': np.random.choice(['Yes', 'No'], n, p=[0.9, 0.1]),
            'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n, p=[0.3, 0.4, 0.3]),
            'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.35, 0.4, 0.25]),
            'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n, p=[0.2, 0.4, 0.4]),
            'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.25, 0.2]),
            'PaperlessBilling': np.random.choice(['Yes', 'No'], n),
            'PaymentMethod': np.random.choice(
                ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
                n, p=[0.35, 0.2, 0.25, 0.2]
            ),
            'MonthlyCharges': np.random.uniform(20, 120, n).round(2),
            'TotalCharges': np.random.uniform(0, 8000, n).round(2),
            'Churn': np.random.choice(['Yes', 'No'], n, p=[0.27, 0.73])
        }
        
        return pd.DataFrame(data)
    
    def test_identify_feature_types(self, sample_data):
        """Test feature type identification."""
        cat, num = identify_feature_types(sample_data)
        
        assert 'gender' in cat
        assert 'Contract' in cat
        assert 'tenure' in num
        assert 'MonthlyCharges' in num
        assert 'customerID' not in cat and 'customerID' not in num
        assert 'Churn' not in cat and 'Churn' not in num
    
    def test_split_data(self, sample_data):
        """Test train/test split."""
        X_train, X_test, y_train, y_test, ids_train, ids_test = split_data(sample_data)
        
        assert len(X_train) + len(X_test) == len(sample_data)
        assert len(y_train) == len(X_train)
        assert len(y_test) == len(X_test)
        assert set(X_train.columns) == set(X_test.columns)
        assert DATA_CONFIG.target_column not in X_train.columns
        assert DATA_CONFIG.id_column not in X_train.columns
    
    def test_split_stratification(self, sample_data):
        """Test that stratification preserves class distribution."""
        X_train, X_test, y_train, y_test, _, _ = split_data(sample_data)
        
        # The split_data function should return numeric y (0/1), but let's verify
        # Convert to numpy array first
        y_train_vals = np.asarray(y_train)
        y_test_vals = np.asarray(y_test)
        
        # If string-like, convert
        if y_train_vals.dtype.kind in ('U', 'S', 'O'):
            y_train_num = np.array([1 if str(v).lower() == 'yes' else 0 for v in y_train_vals], dtype=float)
        else:
            y_train_num = y_train_vals.astype(float)
            
        if y_test_vals.dtype.kind in ('U', 'S', 'O'):
            y_test_num = np.array([1 if str(v).lower() == 'yes' else 0 for v in y_test_vals], dtype=float)
        else:
            y_test_num = y_test_vals.astype(float)
        
        train_rate = float(np.mean(y_train_num))
        test_rate = float(np.mean(y_test_num))
        
        overall_vals = np.asarray(sample_data[DATA_CONFIG.target_column])
        if overall_vals.dtype.kind in ('U', 'S', 'O'):
            overall_rate = float(np.mean([1 if str(v).lower() == 'yes' else 0 for v in overall_vals]))
        else:
            overall_rate = float(np.mean(overall_vals.astype(float)))
        
        # Should be close (within 2%)
        assert abs(train_rate - overall_rate) < 0.02
        assert abs(test_rate - overall_rate) < 0.02
    
    def test_feature_engineer(self, sample_data):
        """Test feature engineering transformer."""
        engineer = FeatureEngineer()
        engineer.fit(sample_data)
        transformed = engineer.transform(sample_data)
        
        # Check new features exist
        expected_features = [
            'avg_monthly_spending', 'tenure_group', 'contract_risk',
            'payment_risk', 'service_count', 'has_internet', 'has_phone',
            'monthly_charges_per_service', 'total_services', 'is_senior',
            'charges_ratio', 'tenure_years', 'high_monthly_charges'
        ]
        
        for feat in expected_features:
            assert feat in transformed.columns, f"Missing feature: {feat}"
        
        # Check no NaN in engineered features
        for feat in expected_features:
            assert not transformed[feat].isnull().any(), f"NaN in {feat}"
    
    def test_preprocessing_pipeline(self, sample_data):
        """Test full preprocessing pipeline."""
        pipeline = PreprocessingPipeline()
        pipeline.fit(sample_data)
        
        assert pipeline.is_fitted
        assert pipeline.preprocessor is not None
        assert len(pipeline.feature_names) > 0
        assert len(pipeline.categorical_features) > 0
        assert len(pipeline.numerical_features) > 0
        
        # Transform
        X_trans, y = pipeline.transform(sample_data)
        assert X_trans.shape[0] == len(sample_data)
        assert X_trans.shape[1] == len(pipeline.feature_names)
    
    def test_preprocessing_fit_transform(self, sample_data):
        """Test fit_transform returns train/test splits."""
        pipeline = PreprocessingPipeline()
        X_train, y_train, X_test, y_test = pipeline.fit_transform(sample_data)
        
        assert X_train.shape[0] + X_test.shape[0] == len(sample_data)
        assert len(y_train) == X_train.shape[0]
        assert len(y_test) == X_test.shape[0]
    
    def test_no_data_leakage(self, sample_data):
        """Test that preprocessing doesn't leak test info to train."""
        # Split first
        X_train_raw, X_test_raw, y_train, y_test, _, _ = split_data(sample_data)
        
        # Fit on train only
        pipeline = PreprocessingPipeline()
        pipeline.fit(pd.concat([X_train_raw, y_train], axis=1))
        
        # Transform both
        X_train_trans, _ = pipeline.transform(pd.concat([X_train_raw, y_train], axis=1))
        X_test_trans, _ = pipeline.transform(pd.concat([X_test_raw, y_test], axis=1))
        
        # Train statistics should not equal test statistics
        # (they're transformed by train-fitted scaler)
        train_mean = X_train_trans.mean(axis=0)
        test_mean = X_test_trans.mean(axis=0)
        
        # At least some features should have different means after transform
        # (since test distribution differs from train)
        diff = np.abs(train_mean - test_mean)
        assert diff.max() > 1e-10  # Some difference expected
    
    def test_create_preprocessing_pipeline(self, sample_data):
        """Test ColumnTransformer creation."""
        cat, num = identify_feature_types(sample_data)
        
        preprocessor = create_preprocessing_pipeline(cat, num)
        
        # Fit and transform
        X = sample_data[cat + num]
        preprocessor.fit(X)
        X_trans = preprocessor.transform(X)
        
        assert X_trans.shape[0] == len(X)
        assert X_trans.shape[1] > len(cat) + len(num)  # One-hot expands categorical
    
    def test_handle_missing_totalcharges(self, sample_data):
        """Test TotalCharges cleaning."""
        from src.data_loader import DataLoader
        
        # Create data with missing TotalCharges - need to convert to object first
        df = sample_data.copy()
        df['TotalCharges'] = df['TotalCharges'].astype(object)
        df.loc[0:10, 'TotalCharges'] = ' '  # Space strings
        df.loc[11:20, 'TotalCharges'] = np.nan  # NaN
        
        loader = DataLoader()
        cleaned = loader.clean_total_charges(df)
        
        # Should be all numeric, no NaN
        assert cleaned['TotalCharges'].dtype in ['float64', 'float32']
        assert not cleaned['TotalCharges'].isnull().any()
        assert (cleaned.loc[0:10, 'TotalCharges'] >= 0).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])