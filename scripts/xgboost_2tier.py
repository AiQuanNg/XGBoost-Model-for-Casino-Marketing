# ============================================================
# SIMPLIFIED 2-TIER MODEL: WHALE vs OTHERS
# Using ONLY 8 original features (no engineered features)
# Q1-Q7 Train, Q8 Test
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Setup paths
root = Path(__file__).parent.parent
DATA = root/'data'
RESULTS = root/'results'/'2tier'
MODELS = root/'models'/'2tier'
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('2-TIER MODEL: WHALE vs OTHERS')
print('Using ONLY 8 Original Features (No Feature Engineering)')
print('Q1-Q7 Train, Q8 Test')
print('=' * 100)

# ============================================================
# LOAD DATA WITH CUSTOMER TIERS
# ============================================================

print('\n' + '=' * 100)
print('LOADING DATA')
print('=' * 100)

# Load data with customer tiers
tier_file = DATA/'processed_data_customer_tiers.csv'
if not tier_file.exists():
    print('\n❌ Error: Customer tier data not found!')
    print(f'   Please run customer_level_segmentation.py first')
    exit(1)

df = pd.read_csv(tier_file)

# Create time index
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

print(f'\n✅ Data loaded successfully')
print(f'   Total records: {len(df):,}')
print(f'   Unique customers: {df["Customer_Key"].nunique():,}')

# ============================================================
# SIMPLIFY TO 2 TIERS: WHALE vs OTHERS
# ============================================================

print('\n' + '=' * 100)
print('CREATING 2-TIER SEGMENTATION')
print('=' * 100)

# Combine Low, Mid, High into "Others"
df['Simple_Tier'] = df['Customer_Tier'].apply(
    lambda x: 'Whale' if x == 'Whale' else 'Others'
)

print(f'\n📊 Original 4-Tier Distribution:')
for tier in ['Low', 'Mid', 'High', 'Whale']:
    count = (df['Customer_Tier'] == tier).sum()
    pct = (count / len(df)) * 100
    print(f'   {tier:<8} {count:>8,} records ({pct:>5.1f}%)')

print(f'\n📊 Simplified 2-Tier Distribution:')
for tier in ['Others', 'Whale']:
    count = (df['Simple_Tier'] == tier).sum()
    pct = (count / len(df)) * 100
    customers = df[df['Simple_Tier'] == tier]['Customer_Key'].nunique()
    print(f'   {tier:<8} {count:>8,} records ({pct:>5.1f}%) - {customers:,} customers')

# ============================================================
# DEFINE FEATURES (ORIGINAL ONLY)
# ============================================================

features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Age', 'Distance_From_Prop', 'PD_Program'
]
target = 'ActualTheo'

print(f'\n📊 Feature Set:')
print(f'   Total features: {len(features)} (original only, NO engineering)')
for i, feat in enumerate(features, 1):
    print(f'   {i}. {feat}')

# ============================================================
# DATA SPLIT: Q1-Q7 TRAIN, Q8 TEST
# ============================================================

print('\n' + '=' * 100)
print('DATA SPLIT - Q1-Q7 TRAIN, Q8 TEST')
print('=' * 100)

train_df = df[df['time_index'] <= 7].copy()
test_df = df[df['time_index'] == 8].copy()

print(f'\nTrain (Q1-Q7): {len(train_df):,} records')
print(f'Test (Q8):     {len(test_df):,} records')

# Split by simplified tier
whale_train = train_df[train_df['Simple_Tier'] == 'Whale']
whale_test = test_df[test_df['Simple_Tier'] == 'Whale']

others_train = train_df[train_df['Simple_Tier'] == 'Others']
others_test = test_df[test_df['Simple_Tier'] == 'Others']

print(f'\n🐋 Whale Tier:')
print(f'   Train: {len(whale_train):,} records ({len(whale_train)/len(train_df)*100:.1f}%)')
print(f'   Test:  {len(whale_test):,} records ({len(whale_test)/len(test_df)*100:.1f}%)')
print(f'   Customers: {whale_train["Customer_Key"].nunique():,}')

print(f'\n👥 Others Tier (Low + Mid + High):')
print(f'   Train: {len(others_train):,} records ({len(others_train)/len(train_df)*100:.1f}%)')
print(f'   Test:  {len(others_test):,} records ({len(others_test)/len(test_df)*100:.1f}%)')
print(f'   Customers: {others_train["Customer_Key"].nunique():,}')

# ============================================================
# MODEL 1: WHALE MODEL
# ============================================================

print('\n' + '=' * 100)
print('TRAINING WHALE MODEL')
print('=' * 100)

X_whale_train = whale_train[features]
y_whale_train = whale_train[target]
X_whale_test = whale_test[features]
y_whale_test = whale_test[target]

print(f'\nWhale Model Configuration:')
print(f'   Training samples: {len(X_whale_train):,}')
print(f'   Test samples: {len(X_whale_test):,}')
print(f'   Features: {len(features)} (original only)')
print(f'   Mean target (train): ${y_whale_train.mean():,.2f}')
print(f'   Std target (train): ${y_whale_train.std():,.2f}')

# Optimized hyperparameters for Whale tier
whale_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    objective='reg:squarederror',
    random_state=42
)

print('\nTraining Whale model...')
whale_model.fit(X_whale_train, y_whale_train, verbose=False)

# Evaluate
y_whale_pred_train = whale_model.predict(X_whale_train)
y_whale_pred_test = whale_model.predict(X_whale_test)

whale_train_r2 = r2_score(y_whale_train, y_whale_pred_train)
whale_train_rmse = np.sqrt(mean_squared_error(y_whale_train, y_whale_pred_train))
whale_test_r2 = r2_score(y_whale_test, y_whale_pred_test)
whale_test_rmse = np.sqrt(mean_squared_error(y_whale_test, y_whale_pred_test))
whale_test_mae = mean_absolute_error(y_whale_test, y_whale_pred_test)

print(f'\n🐋 Whale Model Performance:')
print(f'   Train R²: {whale_train_r2:.4f}, RMSE: ${whale_train_rmse:,.2f}')
print(f'   Test R²:  {whale_test_r2:.4f}, RMSE: ${whale_test_rmse:,.2f}, MAE: ${whale_test_mae:,.2f}')

# Feature importance
whale_importance = pd.DataFrame({
    'Feature': features,
    'Importance': whale_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f'\n   Top 5 Features:')
for idx, row in whale_importance.head(5).iterrows():
    pct = (row['Importance'] / whale_importance['Importance'].sum()) * 100
    print(f'      {row["Feature"]:<25} {pct:>5.1f}%')

# Save model
whale_model_path = MODELS/'whale_model_simple.pkl'
joblib.dump(whale_model, whale_model_path)
print(f'\n✅ Whale model saved to: {whale_model_path}')

# ============================================================
# MODEL 2: OTHERS MODEL
# ============================================================

print('\n' + '=' * 100)
print('TRAINING OTHERS MODEL (Low + Mid + High)')
print('=' * 100)

X_others_train = others_train[features]
y_others_train = others_train[target]
X_others_test = others_test[features]
y_others_test = others_test[target]

print(f'\nOthers Model Configuration:')
print(f'   Training samples: {len(X_others_train):,}')
print(f'   Test samples: {len(X_others_test):,}')
print(f'   Features: {len(features)} (original only)')
print(f'   Mean target (train): ${y_others_train.mean():,.2f}')
print(f'   Std target (train): ${y_others_train.std():,.2f}')

# Optimized hyperparameters for Others tier
others_model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    objective='reg:squarederror',
    random_state=42
)

print('\nTraining Others model...')
others_model.fit(X_others_train, y_others_train, verbose=False)

# Evaluate
y_others_pred_train = others_model.predict(X_others_train)
y_others_pred_test = others_model.predict(X_others_test)

others_train_r2 = r2_score(y_others_train, y_others_pred_train)
others_train_rmse = np.sqrt(mean_squared_error(y_others_train, y_others_pred_train))
others_test_r2 = r2_score(y_others_test, y_others_pred_test)
others_test_rmse = np.sqrt(mean_squared_error(y_others_test, y_others_pred_test))
others_test_mae = mean_absolute_error(y_others_test, y_others_pred_test)

print(f'\n👥 Others Model Performance:')
print(f'   Train R²: {others_train_r2:.4f}, RMSE: ${others_train_rmse:,.2f}')
print(f'   Test R²:  {others_test_r2:.4f}, RMSE: ${others_test_rmse:,.2f}, MAE: ${others_test_mae:,.2f}')

# Feature importance
others_importance = pd.DataFrame({
    'Feature': features,
    'Importance': others_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f'\n   Top 5 Features:')
for idx, row in others_importance.head(5).iterrows():
    pct = (row['Importance'] / others_importance['Importance'].sum()) * 100
    print(f'      {row["Feature"]:<25} {pct:>5.1f}%')

# Save model
others_model_path = MODELS/'others_model_simple.pkl'
joblib.dump(others_model, others_model_path)
print(f'\n✅ Others model saved to: {others_model_path}')

# ============================================================
# COMBINED 2-TIER PERFORMANCE
# ============================================================

print('\n' + '=' * 100)
print('COMBINED 2-TIER MODEL PERFORMANCE')
print('=' * 100)

# Combine predictions
all_actuals = np.concatenate([y_whale_test, y_others_test])
all_predictions = np.concatenate([y_whale_pred_test, y_others_pred_test])
all_tiers = ['Whale'] * len(y_whale_test) + ['Others'] * len(y_others_test)

# Calculate combined metrics
combined_r2 = r2_score(all_actuals, all_predictions)
combined_rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
combined_mae = mean_absolute_error(all_actuals, all_predictions)

print(f'\n🎯 Combined 2-Tier Performance (Q8 Test):')
print(f'   Combined R²:   {combined_r2:.4f}')
print(f'   Combined RMSE: ${combined_rmse:,.2f}')
print(f'   Combined MAE:  ${combined_mae:,.2f}')
print(f'   Total samples: {len(all_actuals):,}')

# Accuracy breakdown
combined_df = pd.DataFrame({
    'Actual': all_actuals,
    'Predicted': all_predictions,
    'Tier': all_tiers
})
combined_df['Percent_Error'] = np.abs((combined_df['Actual'] - combined_df['Predicted']) / 
                                       (combined_df['Actual'] + 1)) * 100

within_10pct = (combined_df['Percent_Error'] <= 10).sum()
within_20pct = (combined_df['Percent_Error'] <= 20).sum()
within_30pct = (combined_df['Percent_Error'] <= 30).sum()

print(f'\n📊 Prediction Accuracy:')
print(f'   Within 10% error: {within_10pct:,} / {len(combined_df):,} ({within_10pct/len(combined_df)*100:.1f}%)')
print(f'   Within 20% error: {within_20pct:,} / {len(combined_df):,} ({within_20pct/len(combined_df)*100:.1f}%)')
print(f'   Within 30% error: {within_30pct:,} / {len(combined_df):,} ({within_30pct/len(combined_df)*100:.1f}%)')

# ============================================================
# SAVE RESULTS
# ============================================================

print('\n' + '=' * 100)
print('SAVING RESULTS')
print('=' * 100)

# Save predictions
predictions_df = pd.DataFrame({
    'Customer_Key': np.concatenate([whale_test['Customer_Key'].values, others_test['Customer_Key'].values]),
    'Tier': all_tiers,
    'Actual': all_actuals,
    'Predicted': all_predictions,
    'Error': all_actuals - all_predictions,
    'Abs_Error': np.abs(all_actuals - all_predictions),
    'Percent_Error': combined_df['Percent_Error'].values
})

predictions_path = RESULTS/'2tier_predictions_Q8.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f'✅ Predictions saved to: {predictions_path}')

# Save feature importance
whale_importance.to_csv(RESULTS/'whale_feature_importance.csv', index=False)
others_importance.to_csv(RESULTS/'others_feature_importance.csv', index=False)
print(f'✅ Feature importance saved')


# ============================================================
# FINAL SUMMARY
# ============================================================

print('\n' + '=' * 100)
print('🎯 FINAL SUMMARY - 2-TIER SIMPLE MODEL')
print('=' * 100)

print(f'\n📊 Performance (Q8 Test):')
print(f'   Combined R²:   {combined_r2:.4f}')
print(f'   Combined RMSE: ${combined_rmse:,.2f}')
print(f'   Combined MAE:  ${combined_mae:,.2f}')

print(f'\n🐋 Whale Tier (8.8% of customers):')
print(f'   Test R²: {whale_test_r2:.4f}')
print(f'   Test RMSE: ${whale_test_rmse:,.2f}')
print(f'   Test samples: {len(whale_test):,}')

print(f'\n👥 Others Tier (91.2% of customers):')
print(f'   Test R²: {others_test_r2:.4f}')
print(f'   Test RMSE: ${others_test_rmse:,.2f}')
print(f'   Test samples: {len(others_test):,}')

print(f'\n💡 KEY INSIGHTS:')
print(f'   ✅ Uses ONLY 8 original features (no engineering needed)')
print(f'   ✅ Simple 2-tier segmentation (Whale vs Others)')
print(f'   ✅ Easy to understand and implement')
print(f'   ✅ R² = {combined_r2:.4f} with minimal complexity')

print('\n' + '=' * 100)
