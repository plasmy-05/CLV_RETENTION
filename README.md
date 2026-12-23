# AI Customer Lifetime Value & Retention Predictor

A complete, production-quality end-to-end Machine Learning system for predicting customer churn, estimating Customer Lifetime Value (CLV), segmenting customers by value-risk, and recommending economically justified retention strategies.

## 🎯 Project Overview

This system transforms customer data into actionable business insights by answering:

1. **Which customers are likely to churn?** - Probability-based churn prediction with calibrated probabilities
2. **What drives churn?** - Feature importance, SHAP explanations, and behavioral analysis
3. **Which customers are most valuable?** - CLV estimation with transparent assumptions
4. **Who should we prioritize for retention?** - Value-risk segmentation (4 quadrants)
5. **What retention action should we take?** - Economic optimization of intervention strategies
6. **Is retention spending justified?** - Expected net benefit analysis per customer

## 🏗️ Architecture

```
customer-clv-retention-predictor/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── config.py                   # Configuration management
├── data/
│   ├── raw/                    # Raw dataset (Telco Churn CSV)
│   └── processed/              # Processed data
├── models/                     # Trained model artifacts
├── reports/                    # Generated reports
├── src/                        # Core ML modules
│   ├── data_loader.py         # Data loading & validation
│   ├── preprocessing.py       # Leakage-safe sklearn pipelines
│   ├── feature_engineering.py # Advanced feature creation
│   ├── eda.py                 # Exploratory data analysis
│   ├── churn_model.py         # Model training & comparison
│   ├── model_evaluation.py    # Evaluation visualizations
│   ├── calibration.py         # Probability calibration & threshold optimization
│   ├── clv_calculator.py      # CLV estimation & sensitivity analysis
│   ├── customer_segmentation.py # Value-risk segmentation
│   ├── retention_engine.py    # Economic retention optimization
│   └── explainability.py      # SHAP & model explanations
├── dashboard/                  # Streamlit dashboard pages
│   ├── overview.py            # Executive KPIs
│   ├── eda_page.py           # Interactive EDA
│   ├── churn_page.py         # Churn predictions
│   ├── clv_page.py           # CLV analysis
│   ├── segmentation_page.py  # Value-risk segments
│   ├── retention_page.py     # Retention recommendations
│   └── model_page.py         # Model performance
├── notebooks/                  # Jupyter notebooks
└── tests/                      # Unit tests
```

## 📊 Dataset

**IBM Telco Customer Churn** (Kaggle)
- 7,043 customers, 21 features
- Target: Churn (Yes/No) - 26.5% churn rate
- Features: Demographics, services, contract, billing, tenure

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download the Telco Customer Churn dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it at:
```
data/raw/telco_customer_churn.csv
```

### 3. Train Models

```bash
python -m src.train_pipeline
```

Or run the complete training pipeline:

```python
from src.churn_model import train_churn_models
from src.data_loader import DataLoader
from src.feature_engineering import engineer_features

loader = DataLoader()
df = loader.load_data()
df = loader.preprocess_initial()
df = engineer_features(df)

results = train_churn_models(df)
print(f"Best model: {results['best_model_name']}")
```

### 4. Launch Dashboard

```bash
streamlit run app.py
```

Navigate to `http://localhost:8501`

## 📈 Dashboard Pages

### 1. Executive Overview
- Portfolio KPIs (total customers, churn rate, CLV, at-risk value)
- Quick insights and action buttons

### 2. Exploratory Data Analysis
- Interactive churn analysis by categorical/numerical features
- Tenure and Monthly Charges deep-dives
- Correlation heatmaps and service analysis

### 3. Churn Prediction
- Upload new customer data for predictions
- Adjustable classification threshold
- Risk categorization (Very High/High/Medium/Low)
- Model metrics and confusion matrix

### 4. CLV Analytics
- Configurable financial assumptions (margin, discount rate, horizon)
- CLV distribution and portfolio valuation
- Sensitivity analysis and scenario comparison
- Top customers by CLV

### 5. Customer Segmentation
- 4-quadrant Value-Risk matrix
- Interactive threshold adjustment
- Segment profiling and comparison
- Downloadable segmented data

### 6. Retention Recommendations
- Economic optimization of interventions
- Configurable intervention types and costs
- Prioritized action plan with net benefit
- Budget-constrained optimization
- Retention playbook by segment

### 7. Model Performance
- Model comparison (Accuracy, Precision, Recall, F1, ROC-AUC)
- ROC and Precision-Recall curves
- Calibration curves and Brier score decomposition
- Feature importance with category breakdown

## 🔬 ML Pipeline

### Preprocessing (Leakage-Safe)
- ColumnTransformer with separate numerical/categorical pipelines
- Stratified train/test split before any fitting
- Feature engineering applied within pipeline

### Models Compared
1. **Logistic Regression** (baseline)
2. **Random Forest** (ensemble)
3. **HistGradientBoosting** (gradient boosting)
4. **XGBoost** (if available)
5. **LightGBM** (if available)

### Hyperparameter Tuning
- RandomizedSearchCV (50 iterations)
- Stratified 5-fold CV
- Optimized for ROC-AUC (primary) + Recall (secondary)

### Class Imbalance Handling
- Class weights in all models
- SMOTE available (applied post-split only)

### Probability Calibration
- Isotonic regression (CalibratedClassifierCV)
- Brier score and calibration curves
- Expected Calibration Error (ECE)

### Threshold Optimization
- Business cost-based (FP/FN costs)
- Capacity-constrained optimization
- Youden's J, F1, Net Benefit criteria

## 💰 CLV Methodology

**Contribution-Based CLV:**

```
CLV = Monthly Net Margin × Expected Lifetime

Monthly Net Margin = MonthlyCharges × Gross Margin % - Servicing Cost

Expected Lifetime = 1 / Monthly Churn Hazard

Monthly Churn Hazard = 1 - (1 - Predicted Churn Prob)^(1/Tenure)
```

### Key Assumptions (Configurable)
- **Gross Margin**: 30% (default)
- **Annual Discount Rate**: 10%
- **Monthly Servicing Cost**: $5
- **Time Horizon**: 24 months
- **Recoverable CLV**: 80%

### Sensitivity Analysis
- Vary each assumption independently
- Scenario comparison (Conservative/Base/Optimistic)

## 👥 Segmentation

**Four Quadrants:**

| Segment | CLV | Churn Risk | Strategy |
|---------|-----|------------|----------|
| 🔴 High Value + High Risk | High | High | Aggressive personalized retention |
| 🟢 High Value + Low Risk | High | Low | Loyalty management & expansion |
| 🟡 Low Value + High Risk | Low | High | Low-cost automated campaigns |
| 🔵 Low Value + Low Risk | Low | Low | Standard engagement |

Thresholds: Configurable (median, percentile, or absolute)

## 🎯 Retention Economics

**Core Formula:**

```
Expected Retention Benefit = Churn Prob × Recoverable CLV × Success Probability
Expected Net Benefit = Expected Retention Benefit - Intervention Cost

Recommend if: Expected Net Benefit > 0
```

### Intervention Types (Configurable)
- **Discounts**: 10%, 20% for 12 months
- **Loyalty Rewards**: One-time credits
- **Premium Support**: Dedicated support tier
- **Contract Upgrades**: Incentivize annual contracts
- **Service Improvements**: Free upgrades

### Portfolio Optimization
- Budget-constrained selection
- Priority by segment + net benefit
- ROI tracking

## 🔍 Explainability

- **Global**: Feature importance (built-in, permutation, SHAP)
- **Local**: SHAP waterfall plots per customer
- **Textual**: Natural language explanations
- **Risk Factors**: Top drivers per prediction

## 📋 Requirements

```
pandas>=2.1.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
streamlit>=1.28.0
plotly>=5.15.0
shap>=0.42.0
imbalanced-learn>=0.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
```

## 🧪 Testing

```bash
python -m pytest tests/
```

## 📁 Outputs

- **Models**: `models/best_model.joblib`, `models/preprocessor.joblib`
- **Reports**: `reports/model_comparison_report.md`
- **Plots**: `reports/eda_plots/`, `reports/evaluation_plots/`
- **Predictions**: Downloadable CSV from dashboard

## ⚠️ Limitations & Future Work

### Current Limitations
- Telco dataset lacks historical transaction data for true CLV
- No A/B test data for intervention success rates (assumptions used)
- Single snapshot - no temporal validation
- Simplified survival model (constant hazard)

### Future Enhancements
- [ ] BG/NBD + Gamma-Gamma probabilistic CLV
- [ ] Causal inference for intervention effects
- [ ] Temporal/out-of-time validation
- [ ] Real-time scoring API
- [ ] Automated retraining pipeline
- [ ] Integration with CRM systems

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit PR with description

## 📄 License

MIT License - see LICENSE file for details.

## 🙏 Acknowledgments

- IBM Telco Customer Churn dataset (Kaggle)
- scikit-learn, XGBoost, LightGBM communities
- SHAP for explainability
- Streamlit for the dashboard framework