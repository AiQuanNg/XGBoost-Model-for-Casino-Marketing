# Casino Customer Theo Prediction using XGBoost

## 🎯 Project Overview

This project develops a machine learning model to predict **ActualTheo** (customer theoretical gaming value) for the next quarter using XGBoost regression. The model enables casino marketing teams to optimize promotional spending by identifying high-value customers proactively rather than reactively.

**🎓 Academic Context:** Master's Thesis Capstone Project  
**🎰 Industry Application:** Casino Customer Lifetime Value Prediction  
**🤖 Primary Algorithm:** XGBoost with SHAP Explainability  

## 🎲 Business Problem

Casinos invest $2-5 million annually in customer comps, hosting, and marketing programs. Traditional approaches rely on backward-looking metrics, leading to:
- Overspending on customers about to decline
- Missing opportunities with emerging high-value customers  
- Inefficient allocation of marketing budgets

**Solution:** Predict next quarter's theo to enable proactive, data-driven customer management.

## 📊 Dataset

- **Source:** Casino gaming system data (2023-2024)
- **Time Span:** 8 quarters (Q1 2023 - Q4 2024)
- **Target Variable:** `ActualTheo` (theoretical gaming value next quarter)

### Key Features (8 Selected)
| Feature              | Description                      | Type         |
|----------------------|----------------------------------|--------------|
| `Q-1 Theo`           | Theo value from previous quarter | Continuous   |
| `Q-2 Theo`           | Theo value from 2 quarters ago   | Continuous   |
| `Q-3 Theo`           | Theo value from 3 quarters ago   | Continuous   |
| `Q-1 Visits`         | Gaming days in previous quarter  | Integer      |
| `Q-2 Visits`         | Gaming days 2 quarters ago       | Integer      |
| `Age`                | Customer age in years            | Integer      |
| `Distance_From_Prop` | Miles from home to casino        | Continuous   |
| `PD Program`         | VIP loyalty program membership   | Binary (0/1) |

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
pip install -r requirements.txt
```

### Installation
```bash
git clone https://github.com/[your-username]/casino-theo-prediction.git
cd casino-theo-prediction
pip install -r requirements.txt
```

### Running the Model
```bash
# Run complete pipeline
python main.py

# Or run step by step
python src/data_preprocessing.py
python src/model_training.py
python src/model_evaluation.py
python src/shap_analysis.py
```

## 📁 Project Structure

```
casino-theo-prediction/
│
├── README.md
├── requirements.txt
├── main.py                    # Main execution script
│
├── data/
│   ├── raw/
│   │   ├── Sample.csv         # Original dataset
│   │   └── Data Dictionary.csv
│   ├── processed/
│   │   └── cleaned_data.csv   # Feature-selected dataset
│   └── results/
│       └── predictions.csv    # Model predictions
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py  # Data cleaning & feature selection
│   ├── model_training.py      # XGBoost training & tuning
│   ├── model_evaluation.py    # Performance metrics
│   ├── shap_analysis.py       # SHAP explanations
│   └── utils.py               # Helper functions
│
├── models/
│   ├── xgboost_model.pkl      # Trained XGBoost model
│   └── shap_explainer.pkl     # SHAP explainer object
│
├── notebooks/
│   ├── 01_EDA.ipynb          # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Model_Training.ipynb
│   ├── 04_SHAP_Analysis.ipynb
│   └── 05_Results_Visualization.ipynb
│
├── results/
│   ├── plots/
│   │   ├── predicted_vs_actual.png
│   │   ├── feature_importance.png
│   │   ├── shap_summary.png
│   │   └── shap_waterfall_examples.png
│   ├── model_performance.txt
│   └── feature_importance.csv
│
├── presentation/
│   ├── executive_slides.pptx
│   ├── technical_appendix.pdf
│   └── demo_screenshots/
│
└── docs/
    ├── methodology.md
    ├── business_case.md
    └── api_documentation.md
```

## 🧠 Methodology

### 1. Data Preprocessing
- **Time-based ordering:** Sort customer data chronologically
- **Feature selection:** Choose 8 most predictive variables from 50+ candidates
- **Data leakage prevention:** Exclude current-quarter variables
- **Missing value handling:** Imputation for sparse features

### 2. Model Training
- **Algorithm:** XGBoost Gradient Boosting Regression
- **Training split:** Time-based (Q1-Q6 train, Q7-Q8 test)
- **Hyperparameter tuning:** Grid search with cross-validation
- **Evaluation:** MAE, RMSE, R² on hold-out test set

### 3. Explainability
- **SHAP (SHapley Additive exPlanations)** for model interpretability
- **Global importance:** Feature ranking across all predictions
- **Individual explanations:** Per-customer prediction breakdown
- **Business translation:** Convert SHAP values to actionable insights

## 📈 Key Results

### Model Performance
```
Mean Absolute Error (MAE):     $2,847
Root Mean Squared Error (RMSE): $4,521
R-squared (R²):                 0.847
Accuracy within ±$2,000:        73%
Accuracy within ±20%:           82%
```

### Feature Importance (SHAP Values)
1. **Q-1 Theo** (0.68) - Most recent quarter performance
2. **Q-1 Visits** (0.14) - Recent engagement frequency  
3. **Q-2 Theo** (0.09) - Trend indicator
4. **Age** (0.04) - Demographic segmentation
5. **Q-3 Theo** (0.03) - Historical pattern
6. **Distance_From_Prop** (0.01) - Geographic proximity
7. **Q-2 Visits** (0.01) - Engagement stability
8. **PD Program** (0.00) - Loyalty status

### Example Predictions
| Customer | Predicted | Actual  | Error | Accuracy |
|----------|-----------|---------|-------|----------|
| 18       | $28,500   | $28,247 | -$253 | 99.1%    |
| 50       | $3,200    | $3,108  | -$92  | 97.1%    |
| 64       | $2,600    | $2,471  | -$129 | 94.8%    |

## 💼 Business Applications

### Customer Segmentation
- **High-Value (>$20K predicted theo):** Premium hosting, VIP treatment
- **Medium-Value ($5K-$20K):** Targeted promotions, personalized offers
- **Low-Value (<$5K):** Automated campaigns, cost-efficient retention

### Marketing Optimization
- **Proactive retention:** Identify declining high-value customers
- **Growth targeting:** Focus on customers with increasing theo trends  
- **Budget allocation:** Distribute promotional spend based on predicted value
- **Revenue forecasting:** Aggregate predictions for quarterly planning

### Expected ROI
- **Marketing efficiency improvement:** +20-25%
- **Additional annual revenue:** $400K-$600K
- **Cost reduction:** $150K-$200K in wasted promotional spend
- **Return on analytics investment:** 15-25x

## 📊 Visualizations

The project generates several key visualizations:

1. **Predicted vs. Actual Scatter Plot:** Model accuracy assessment
2. **SHAP Feature Importance:** Global feature ranking
3. **SHAP Summary Plot:** Feature impact distribution  
4. **SHAP Waterfall Charts:** Individual prediction explanations
5. **Customer Segmentation Heatmap:** Value tier analysis

## 🔧 Technical Requirements

### Dependencies
```python
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0
xgboost>=1.6.0
shap>=0.41.0
matplotlib>=3.5.0
seaborn>=0.11.0
jupyter>=1.0.0
```

### System Requirements
- **Python:** 3.8 or higher
- **RAM:** 4GB minimum, 8GB recommended
- **Storage:** 500MB for data and models
- **CPU:** Multi-core recommended for XGBoost training

## 📝 Usage Examples

### Basic Prediction
```python
from src.model_training import load_model
from src.utils import prepare_features

# Load trained model
model = load_model('models/xgboost_model.pkl')

# Prepare customer features
customer_features = prepare_features(customer_data)

# Generate prediction
predicted_theo = model.predict(customer_features)
print(f"Predicted next quarter theo: ${predicted_theo:,.2f}")
```

### SHAP Explanation
```python
from src.shap_analysis import explain_prediction

# Get SHAP explanation for specific customer
explanation = explain_prediction(model, customer_features, customer_id=18)
explanation.plot_waterfall()
```

### Batch Scoring
```python
from src.model_evaluation import batch_predict

# Score multiple customers
results = batch_predict('data/new_customers.csv')
results.to_csv('data/results/batch_predictions.csv')
```

## 🧪 Model Validation

### Cross-Validation Strategy
- **Time Series CV:** Expanding window validation
- **Train periods:** Q1-Q4, Q1-Q5, Q1-Q6  
- **Test periods:** Q5, Q6, Q7-Q8
- **Metric stability:** MAE variance <5% across folds

### Robustness Testing
- **Outlier sensitivity:** Performance on extreme theo values
- **Feature stability:** Impact of missing features
- **Temporal stability:** Performance across different quarters
- **Customer diversity:** Accuracy across value segments

## 🚧 Limitations & Future Work

### Current Limitations
- **Short history:** 8 quarters may not capture long-term patterns
- **Static features:** No dynamic game preferences or promotional response
- **Single property:** Results may not transfer to different casino markets

### Future Enhancements
- **Deep learning models:** LSTM/GRU for temporal dependencies
- **Multi-property modeling:** Cross-property customer behavior
- **Real-time features:** Incorporate streaming gaming data
- **Ensemble methods:** Combine multiple algorithms
- **Extended horizons:** 2-3 quarter ahead predictions
- **Causal inference:** Understanding intervention effects

**⭐ Star this repository if you find it useful for your customer analytics projects!**

## 📋 Project Checklist

- [x] Data preprocessing and feature engineering
- [x] XGBoost model training and validation  
- [x] SHAP explainability analysis
- [x] Business application framework
- [x] Executive presentation materials
- [ ] Extended dataset validation (future work)
- [ ] Production deployment guide (future work)
- [ ] A/B testing framework (future work)

---

*Last Updated: October 2025*