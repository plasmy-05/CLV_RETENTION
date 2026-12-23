"""
Complete training pipeline script.
Run this to train all models and generate artifacts.
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from config import PROJECT_ROOT, RAW_DATA_DIR, MODELS_DIR, REPORTS_DIR
from src.data_loader import DataLoader
from src.feature_engineering import engineer_features
from src.churn_model import train_churn_models
from src.clv_calculator import calculate_clv_portfolio
from src.customer_segmentation import segment_customers
from src.retention_engine import run_retention_analysis
from src.eda import run_eda
from src.model_evaluation import ModelEvaluator

import joblib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_full_pipeline(data_path: Path = None):
    """Run the complete training pipeline."""
    
    logger.info("="*60)
    logger.info("STARTING FULL TRAINING PIPELINE")
    logger.info("="*60)
    
    # 1. Load and preprocess data
    logger.info("\n1. Loading data...")
    loader = DataLoader(data_path)
    df = loader.load_data()
    logger.info(f"Raw data shape: {df.shape}")
    
    df = loader.preprocess_initial()
    logger.info(f"After initial preprocessing: {df.shape}")
    
    df = engineer_features(df)
    logger.info(f"After feature engineering: {df.shape}")
    
    # 2. EDA
    logger.info("\n2. Running EDA...")
    eda_summary, eda_figures = run_eda(df, REPORTS_DIR / "eda_plots")
    logger.info(f"Churn rate: {eda_summary['churn_distribution']['percentages'].get(1, 0):.1f}%")
    
    # 3. Train churn models
    logger.info("\n3. Training churn models...")
    model_results = train_churn_models(df, save_models=True)
    
    best_model_name = model_results['best_model_name']
    best_model = model_results['best_model']
    calibrated_model = model_results['calibrated_model']
    preprocessor = model_results['preprocessor']
    feature_names = model_results['feature_names']
    
    logger.info(f"Best model: {best_model_name}")
    
    # 4. Generate predictions on full dataset
    logger.info("\n4. Generating predictions on full dataset...")
    
    # Prepare features
    X = df.drop(columns=['Churn', 'customerID'], errors='ignore')
    X_transformed = preprocessor.transform(X)
    
    # Get predictions from calibrated model
    churn_probs = calibrated_model.predict_proba(X_transformed)[:, 1]
    churn_preds = (churn_probs >= 0.5).astype(int)
    
    # Add predictions to dataframe
    df['predicted_churn_prob'] = churn_probs
    df['predicted_churn'] = churn_preds
    
    # 5. Calculate CLV
    logger.info("\n5. Calculating CLV...")
    clv_df, clv_summary = calculate_clv_portfolio(df, churn_probs)
    logger.info(f"Total Portfolio CLV: ${clv_summary['total_estimated_clv']:,.0f}")
    logger.info(f"Average CLV: ${clv_summary['mean_clv']:,.0f}")
    
    # 6. Segment customers
    logger.info("\n6. Segmenting customers...")
    segmented_df, segment_stats = segment_customers(clv_df)
    
    for segment, stats in segment_stats.items():
        logger.info(f"  {segment}: {stats['count']} customers ({stats['percentage']:.1f}%), "
                   f"Avg CLV: ${stats['mean_clv']:,.0f}")
    
    # 7. Retention analysis
    logger.info("\n7. Running retention analysis...")
    full_plan, action_report, impact = run_retention_analysis(segmented_df)
    
    logger.info(f"Recommended actions: {len(action_report)}")
    logger.info(f"Total intervention cost: ${impact['total_intervention_cost']:,.0f}")
    logger.info(f"Total net benefit: ${impact['total_net_benefit']:,.0f}")
    logger.info(f"Expected churns prevented: {impact['expected_churn_prevented']:.1f}")
    logger.info(f"ROI: {impact['roi']:.1%}")
    
    # 8. Save final enriched dataset
    logger.info("\n8. Saving enriched dataset...")
    output_path = PROJECT_ROOT / "data" / "processed" / "customer_enriched.csv"
    segmented_df.to_csv(output_path, index=False)
    logger.info(f"Saved to {output_path}")
    
    # 9. Generate evaluation plots
    logger.info("\n9. Generating evaluation plots...")
    evaluator = ModelEvaluator(model_results['all_results'])
    evaluator.generate_all_evaluation_plots(REPORTS_DIR / "evaluation_plots")
    
    # 10. Save retention action report
    action_report_path = REPORTS_DIR / "retention_action_report.csv"
    action_report.to_csv(action_report_path, index=False)
    logger.info(f"Retention action report saved to {action_report_path}")
    
    # 11. Save portfolio summary
    portfolio_summary = {
        'total_customers': int(len(df)),
        'churn_rate': float(df['Churn'].mean()),
        'avg_churn_prob': float(churn_probs.mean()),
        'high_risk_customers': int((churn_probs >= 0.5).sum()),
        'total_portfolio_clv': float(clv_summary['total_estimated_clv']),
        'avg_clv': float(clv_summary['mean_clv']),
        'median_clv': float(clv_summary['median_clv']),
        'clv_at_risk': float(clv_df[clv_df['predicted_churn_prob'] > 0.5]['estimated_clv'].sum()),
        'segment_distribution': {k: v['count'] for k, v in segment_stats.items()},
        'retention_impact': impact,
        'best_model': best_model_name,
        'model_metrics': model_results['all_results'][best_model_name]['eval_results']
    }
    
    import json
    with open(REPORTS_DIR / "portfolio_summary.json", 'w') as f:
        json.dump(portfolio_summary, f, indent=2)
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("="*60)
    
    return {
        'data': df,
        'segmented_data': segmented_df,
        'clv_data': clv_df,
        'model_results': model_results,
        'clv_summary': clv_summary,
        'segment_stats': segment_stats,
        'retention_plan': full_plan,
        'action_report': action_report,
        'portfolio_summary': portfolio_summary
    }


if __name__ == "__main__":
    # Default data path
    data_path = RAW_DATA_DIR / "telco_customer_churn.csv"
    
    if not data_path.exists():
        logger.error(f"Data not found at {data_path}")
        logger.error("Please download the Telco Customer Churn dataset from Kaggle")
        logger.error(f"and place it at {data_path}")
        sys.exit(1)
    
    results = run_full_pipeline(data_path)
    
    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETE")
    print("="*60)
    print(f"Best Model: {results['model_results']['best_model_name']}")
    print(f"Total Customers: {len(results['data']):,}")
    print(f"Portfolio CLV: ${results['clv_summary']['total_estimated_clv']:,.0f}")
    print(f"Retention Actions: {len(results['action_report'])}")
    print(f"Net Benefit: ${results['portfolio_summary']['retention_impact']['total_net_benefit']:,.0f}")
    print("\nNext steps:")
    print("  streamlit run app.py")