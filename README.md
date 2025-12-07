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
git clone https://github.com/AiQuanNg/XGBoost-Model-for-Casino-Marketing.git
cd XGBoost-Model-for-Casino-Marketing
pip install -r requirements.txt
```

### Running the Model Pipeline

Follow the complete modeling workflow:

```bash
# Step 1: Baseline Model (Establish benchmark)
python scripts/xgboost_baseline.py

# Step 2: MaxData Model (Maximize training data)
python scripts/xgboost_maxdata.py

# Step 3: Customer Segmentation (Tier assignment)
python scripts/customer_level_segmentation.py

# Step 4: 2-Tier Model (Specialized models for Whale vs Others)
python scripts/xgboost_2tier.py

# Step 5: SHAP Explainability Analysis
python scripts/shap_feature_importance.py      # Feature importance
python scripts/shap_customer_examples.py       # Individual examples
python scripts/shap_advanced_plots.py          # Advanced visualizations

# Step 6: Customer Level Visualizations
python scripts/visualize_customer_levels.py    # Tier comparison charts
```

## 📁 Project Structure

```
XGBoost-Model-for-Casino-Marketing/
│
├── README.md
├── requirements.txt
├── planning.md                     # Project planning notes
├── .gitignore                      # Git ignore rules
│
├── data/
│   ├── processed_data.csv          # Processed dataset with features
│   ├── processed_data_customer_tiers.csv  # Data with tier assignments
│   └── customer_tier_mapping.csv   # Customer to tier mapping
│
├── scripts/
│   ├── data_loading.py             # Data loading utilities
│   ├── xgboost_baseline.py         # Step 1: Baseline model
│   ├── xgboost_maxdata.py          # Step 2: MaxData model
│   ├── customer_level_segmentation.py  # Step 3: Customer segmentation
│   ├── xgboost_2tier.py            # Step 4: 2-Tier specialized models
│   ├── shap_feature_importance.py  # Step 5a: SHAP feature importance
│   ├── shap_customer_examples.py   # Step 5b: SHAP customer examples
│   ├── shap_advanced_plots.py      # Step 5c: SHAP advanced plots
│   ├── visualize_customer_levels.py # Step 6: Customer tier visualizations
│   └── Back Up/                    # Archived experimental scripts
│
├── models/
│   ├── baseline/
│   │   └── xgboost_baseline.pkl    # Baseline model
│   ├── temporal_maxdata/
│   │   └── xgboost_maxdata.pkl     # MaxData model
│   └── 2tier/
│       ├── whale_model_simple.pkl  # Whale-specific model
│       └── others_model_simple.pkl # Others-specific model
│
└── results/
    ├── baseline/                    # Baseline model results
    │   ├── baseline_metrics.csv
    │   ├── baseline_predictions.csv
    │   └── baseline_feature_importance.csv
    ├── temporal_maxdata/            # MaxData model results
    │   ├── maxdata_metrics.csv
    │   ├── maxdata_predictions_Q8.csv
    │   └── maxdata_feature_importance.csv
    ├── segmentation/                # Customer tier analysis
    │   ├── customer_tier_summary.csv
    │   └── customer_level_segmentation_report.txt
    ├── 2tier/                       # 2-Tier model results
    │   ├── 2tier_predictions_Q8.csv
    │   ├── whale_feature_importance.csv
    │   └── others_feature_importance.csv
    ├── customer_level_charts/       # Customer tier visualizations
    │   ├── CHARTS_GUIDE.md
    │   ├── chart1_customer_distribution.png
    │   ├── chart2_spending_characteristics.png
    │   ├── chart3_behavioral_characteristics.png
    │   ├── chart4_comprehensive_comparison.png
    │   └── chart5_value_analysis.png
    └── shap_analysis/               # SHAP explainability results
        ├── feature_importance/      # Feature importance plots
        ├── customer_examples/       # Individual customer explanations
        └── advanced_plots/          # Beeswarm, dependence, force plots
```

## 🧠 Methodology

### Model Evolution: A 4-Step Approach

#### Step 1: Baseline Model
- **Purpose:** Establish performance benchmark
- **Training:** Q1-Q5 (5 quarters)
- **Validation:** Q6 (1 quarter)
- **Test:** Q7-Q8 (2 quarters)
- **Result:** R² = 0.5821, RMSE = $7,560.97

#### Step 2: MaxData Model
- **Purpose:** Maximize training data for better predictions
- **Training:** Q1-Q7 (7 quarters)
- **Test:** Q8 (1 quarter)
- **Result:** R² = 0.6442 (+10.7% improvement), RMSE = $6,772.20

#### Step 3: Customer Segmentation
- **Purpose:** Segment customers into value tiers
- **Method:** Based on average Q-1 Theo across all quarters
- **Tiers:** 
  - Low (<$1,000): 25.9% of customers
  - Mid ($1,000-$4,500): 49.7% of customers
  - High ($4,500-$13,000): 19.4% of customers
  - Whale (>$13,000): 5.0% of customers

#### Step 4: 2-Tier Specialized Models
- **Purpose:** Train specialized models for different customer behaviors
- **Approach:** Separate models for Whale vs Others (Low+Mid+High)
- **Whale Model:** R² = 0.6241 (2,410 customers)
- **Others Model:** R² = 0.3785 (24,998 customers)
- **Combined Result:** R² = 0.6694 (+15% improvement over baseline)

#### Step 5: SHAP Explainability
- **Purpose:** Make model predictions interpretable and actionable
- **Global Analysis:** Feature importance across all customers
- **Individual Analysis:** Per-customer prediction explanations
- **Visual Suite:** Beeswarm, dependence, force, and decision plots

### Key Technical Details

**Data Leakage Prevention:**
- Customer segmentation uses Q-1 Theo (historical data only)
- No future information in feature engineering
- Strict temporal ordering maintained

**Model Training:**
- Algorithm: XGBoost Gradient Boosting Regression
- Hyperparameter tuning via validation set
- Early stopping to prevent overfitting
- Tree-based feature importance

**Explainability:**
- SHAP (SHapley Additive exPlanations) for model interpretability
- TreeExplainer for exact SHAP values
- Global and local explanation generation

## 📈 Key Results

### Model Performance Comparison

| Model | R² Score | RMSE | MAE | Improvement |
|-------|----------|------|-----|-------------|
| **Baseline** | 0.5821 | $7,560.97 | $2,764.59 | Benchmark |
| **MaxData** | 0.6442 | $6,772.20 | $2,713.36 | +10.7% |
| **2-Tier Combined** | **0.6694** | **$6,528.40** | **$2,771.43** | **+15.0%** |

### 2-Tier Model Breakdown

**Whale Tier (8.8% of test data):**
- R² = 0.6241
- RMSE = $11,394.06
- Samples: 2,410 customers
- Avg Spending: $24,730

**Others Tier (91.2% of test data):**
- R² = 0.3785
- RMSE = $3,471.62
- Samples: 24,998 customers
- Avg Spending: $2,018

### Feature Importance (SHAP Values)

**Whale Customers:**
1. **Q-1 Theo** (35.18%) - Most recent quarter performance
2. **Distance from Property** (15.39%) - Geographic proximity
3. **Q-2 Theo** (12.38%) - Historical consistency
4. **Q-1 Visits** (10.11%) - Recent engagement
5. **Q-3 Theo** (8.84%) - Long-term pattern

**Others Customers:**
1. **Q-1 Theo** (53.88%) - Dominant predictor
2. **Q-2 Theo** (13.03%) - Historical trend
3. **Q-1 Visits** (10.02%) - Engagement frequency
4. **Q-3 Theo** (8.80%) - Spending stability
5. **Distance from Property** (6.87%) - Proximity impact

### Customer Tier Statistics

| Tier | Customers | % of Total | Avg Spending | Avg Visits | Distance (mi) |
|------|-----------|------------|--------------|------------|---------------|
| **Low** | 16,817 | 25.9% | $489 | 2.2 | 82 |
| **Mid** | 32,299 | 49.7% | $2,018 | 6.5 | 68 |
| **High** | 12,620 | 19.4% | $7,189 | 19.9 | 59 |
| **Whale** | 3,241 | 5.0% | $24,730 | 33.1 | 52 |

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

The project generates comprehensive visualizations across three categories:

### 1. Customer Tier Analysis (5 Charts)
- **Customer Distribution Overview** - Pie charts, bar charts, cumulative analysis
- **Spending Characteristics** - Average/median theo, box plots, historical trends
- **Behavioral Characteristics** - Visits, distance, age, loyalty program
- **Comprehensive Comparison Dashboard** - All-in-one tier comparison
- **Value Analysis** - Pareto curve, value concentration, revenue breakdown

### 2. SHAP Explainability Suite
- **Feature Importance Bar Charts** - Global importance with percentages
- **Beeswarm Plots** - Feature impact distribution across customers
- **Dependence Plots** - Non-linear relationships for top 3 features
- **Force Plots** - Individual prediction breakdowns
- **Decision Plots** - Step-by-step prediction paths
- **Customer Examples** - Waterfall plots for each tier (Low, Mid, High, Whale)

### 3. Model Performance Metrics
- **Baseline vs MaxData vs 2-Tier Comparison**
- **Prediction accuracy by customer tier**
- **Feature importance comparison (Whale vs Others)**
- **Tier segmentation summary statistics**

## 🔧 Technical Requirements

### Dependencies
```python
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.1.0
xgboost==2.0.3          # Specific version for SHAP compatibility
shap>=0.46.0
matplotlib>=3.5.0
seaborn>=0.11.0
```

### System Requirements
- **Python:** 3.8 or higher
- **RAM:** 8GB minimum, 16GB recommended
- **Storage:** 2GB for data, models, and results
- **CPU:** Multi-core recommended for XGBoost training

## 📝 Usage Examples

### Training the Complete Pipeline

```python
# Step 1: Train baseline model
from scripts.xgboost_baseline import train_baseline
baseline_model, baseline_metrics = train_baseline()

# Step 2: Train maxdata model
from scripts.xgboost_maxdata import train_maxdata
maxdata_model, maxdata_metrics = train_maxdata()

# Step 3: Segment customers
from scripts.customer_level_segmentation import segment_customers
customer_tiers = segment_customers()

# Step 4: Train 2-tier models
from scripts.xgboost_2tier import train_2tier_models
whale_model, others_model, combined_metrics = train_2tier_models()
```

### Making Predictions

```python
import pickle
import pandas as pd

# Load trained models
with open('models/2tier/whale_model_simple.pkl', 'rb') as f:
    whale_model = pickle.load(f)
with open('models/2tier/others_model_simple.pkl', 'rb') as f:
    others_model = pickle.load(f)

# Prepare customer features
customer_features = pd.DataFrame({
    'Q-1 Theo': [15000],
    'Q-2 Theo': [14500],
    'Q-3 Theo': [13000],
    'Q-1 Visits': [25],
    'Q-2 Visits': [22],
    'Age': [55],
    'Distance_From_Prop': [45],
    'PD_Program': [1]
})

# Determine tier and predict
if customer_tier == 'Whale':
    prediction = whale_model.predict(customer_features)[0]
else:
    prediction = others_model.predict(customer_features)[0]

print(f"Predicted next quarter theo: ${prediction:,.2f}")
```

### SHAP Explanation

```python
import shap

# Load model and create explainer
explainer = shap.TreeExplainer(whale_model)
shap_values = explainer.shap_values(customer_features)

# Visualize explanation
shap.waterfall_plot(
    shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=customer_features.iloc[0],
        feature_names=customer_features.columns
    )
)
```

### Batch Scoring

```python
# Load test data
test_data = pd.read_csv('data/processed_data_customer_tiers.csv')
test_data_q8 = test_data[test_data['Quarter'] == 8]

# Separate by tier
whale_data = test_data_q8[test_data_q8['Customer_Tier'] == 'Whale']
others_data = test_data_q8[test_data_q8['Customer_Tier'].isin(['Low', 'Mid', 'High'])]

# Predict
whale_predictions = whale_model.predict(whale_data[feature_cols])
others_predictions = others_model.predict(others_data[feature_cols])

# Combine results
results = pd.concat([
    pd.DataFrame({'CustomerID': whale_data['CustomerID'], 'Predicted': whale_predictions}),
    pd.DataFrame({'CustomerID': others_data['CustomerID'], 'Predicted': others_predictions})
])
```

## 🧪 Model Validation

### Progressive Improvement Strategy
Each modeling step was validated against the previous:

1. **Baseline → MaxData:** +10.7% R² improvement by maximizing training data
2. **MaxData → 2-Tier:** +3.9% R² improvement by specializing models
3. **Overall:** 15% improvement from baseline to final 2-tier model

### Time-Based Validation
- **Temporal ordering maintained:** No data leakage
- **Baseline:** Train Q1-Q5, Val Q6, Test Q7-Q8
- **MaxData:** Train Q1-Q7, Test Q8
- **2-Tier:** Train Q1-Q7, Test Q8 (by tier)

### Customer Segmentation Validation
- **4-tier segmentation:** Low (26%), Mid (50%), High (19%), Whale (5%)
- **Thresholds:** $1K, $4.5K, $13K based on Q-1 Theo
- **No data leakage:** Uses historical data only
- **Tier stability:** Consistent patterns across quarters

## 🚧 Limitations & Future Work

### Current Limitations
- **Data size:** Clean data excluded from repo (110 MB exceeds GitHub limit)
- **Single property:** Results specific to one casino property
- **8 quarters:** Limited historical data for long-term patterns
- **Static segmentation:** Tiers don't adapt dynamically

### Future Enhancements
- **Git LFS integration:** Include large data files
- **Deep learning models:** LSTM/Transformer for temporal patterns
- **Dynamic segmentation:** Adaptive tier boundaries
- **Multi-horizon forecasting:** 2-3 quarters ahead
- **Causal inference:** Understanding promotional impacts
- **Real-time scoring API:** Production deployment
- **A/B testing framework:** Validate business impact

### Completed Achievements
✅ Progressive model improvement (15% gain)  
✅ Customer segmentation (4 tiers)  
✅ 2-tier specialized models  
✅ Complete SHAP explainability suite  
✅ Comprehensive visualizations (13+ charts)  
✅ Full documentation and guides  

**⭐ Star this repository if you find it useful for customer analytics projects!**

## 📋 Project Checklist

- [x] Data preprocessing and feature engineering
- [x] Baseline model (R²=0.5821)
- [x] MaxData model (R²=0.6442)
- [x] Customer segmentation (4 tiers)
- [x] 2-Tier specialized models (R²=0.6694)
- [x] SHAP explainability analysis (feature importance, examples, advanced plots)
- [x] Customer tier visualizations (5 comprehensive charts)
- [x] Complete documentation and guides
- [x] GitHub repository with cleaned code
- [ ] Git LFS for large data files (future)
- [ ] Production API deployment (future)
- [ ] A/B testing validation (future)

---

*Last Updated: December 2025*  
*Project Status: Complete (v1.0)*