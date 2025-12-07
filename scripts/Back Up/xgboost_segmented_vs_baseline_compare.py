import pandas as pd
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

root = Path(__file__).parent.parent
DATA = root/'data'
RESULTS = root/'results'/'comparison'
MODELS_BASELINE = root/'models'/'baseline'
MODELS_SEGMENTATION = root/'models'/'segmentation'

RESULTS.mkdir(parents=True, exist_ok=True)

# Load baseline model (must be previously trained)
baseline_model = joblib.load(MODELS_BASELINE/'xgboost_baseline.pkl')

# Load all tier-specific models
tier_order = ['Low', 'Mid', 'High', 'Whale']
tier_models = {}
for tier in tier_order:
    path = MODELS_SEGMENTATION/f'xgboost_{tier.lower()}_tier.pkl'
    try:
        tier_models[tier] = joblib.load(path)
    except:
        print(f"⚠️ Model for {tier} tier not found, skipping.")

# Load processed test data with tier info
df = pd.read_csv(DATA/'processed_data_customer_tiers.csv')
features = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
            'Q-1 Visits', 'Q-2 Visits',
            'Age', 'Distance_From_Prop', 'PD_Program']
target = 'ActualTheo'

# Compute time_index as before
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

# Restrict to test period only (Q7-8)
test_df = df[df['time_index'] > 6].copy()

metrics = []
for tier in tier_order:
    tier_test = test_df[test_df['Customer_Tier'] == tier]
    if not len(tier_test) or tier not in tier_models:
        continue
    X_test, y_test = tier_test[features], tier_test[target]
    # 1. Baseline prediction
    pred_base = baseline_model.predict(X_test)
    # 2. Segmented (tier) prediction
    pred_tier = tier_models[tier].predict(X_test)
    
    mbase = {
        'model': 'baseline',
        'tier': tier,
        'N': len(y_test),
        'R2': r2_score(y_test, pred_base),
        'RMSE': np.sqrt(mean_squared_error(y_test, pred_base)),
        'MAE': mean_absolute_error(y_test, pred_base)
    }
    mtier = {
        'model': 'segmented',
        'tier': tier,
        'N': len(y_test),
        'R2': r2_score(y_test, pred_tier),
        'RMSE': np.sqrt(mean_squared_error(y_test, pred_tier)),
        'MAE': mean_absolute_error(y_test, pred_tier)
    }
    metrics.extend([mbase, mtier])
    # Print comparison
    print(f"TIER: {tier:>5} | Baseline R2={mbase['R2']:.3f}, Segmented R2={mtier['R2']:.3f} | "
          f"Baseline RMSE=${mbase['RMSE']:,.2f}, Segmented RMSE=${mtier['RMSE']:,.2f}")

# Output as DataFrame and save
met_df = pd.DataFrame(metrics)
met_df.to_csv(RESULTS/'segmented_vs_baseline_test_metrics.csv', index=False)
print("\nComparison saved to results/segmented_vs_baseline_test_metrics.csv")
