"""
AI Customer CLV & Retention Predictor - Core ML Modules
"""
from .data_loader import DataLoader, load_and_inspect
from .preprocessing import (
    PreprocessingPipeline, create_preprocessing_pipeline,
    identify_feature_types, split_data, FeatureEngineer,
    prepare_data_for_modeling, save_preprocessor, load_preprocessor
)
from .feature_engineering import AdvancedFeatureEngineer, engineer_features, get_engineered_feature_list
from .eda import EDAAnalyzer, run_eda
from .churn_model import ChurnModelTrainer, train_churn_models
from .model_evaluation import ModelEvaluator, evaluate_model_predictions
from .calibration import ProbabilityCalibrator, ThresholdOptimizer, compare_calibration_methods
from .clv_calculator import CLVCalculator, CLVAssumptions, calculate_clv_portfolio
from .customer_segmentation import CustomerSegmenter, RetentionSegmenter, segment_customers
from .retention_engine import RetentionEngine, InterventionEconomics, run_retention_analysis
from .explainability import ModelExplainer, explain_model_predictions

__version__ = "1.0.0"

__all__ = [
    # Data
    "DataLoader", "load_and_inspect",
    # Preprocessing
    "PreprocessingPipeline", "create_preprocessing_pipeline",
    "identify_feature_types", "split_data", "FeatureEngineer",
    "prepare_data_for_modeling", "save_preprocessor", "load_preprocessor",
    # Feature Engineering
    "AdvancedFeatureEngineer", "engineer_features", "get_engineered_feature_list",
    # EDA
    "EDAAnalyzer", "run_eda",
    # Modeling
    "ChurnModelTrainer", "train_churn_models",
    # Evaluation
    "ModelEvaluator", "evaluate_model_predictions",
    # Calibration
    "ProbabilityCalibrator", "ThresholdOptimizer", "compare_calibration_methods",
    # CLV
    "CLVCalculator", "CLVAssumptions", "calculate_clv_portfolio",
    # Segmentation
    "CustomerSegmenter", "RetentionSegmenter", "segment_customers",
    # Retention
    "RetentionEngine", "InterventionEconomics", "run_retention_analysis",
    # Explainability
    "ModelExplainer", "explain_model_predictions",
]