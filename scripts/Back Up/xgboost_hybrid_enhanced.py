# ============================================================
# HYBRID MODEL WITH ENHANCED FEATURES
# Whale-specific model + Non-segmented for others
# Q1-Q7 Train, Q8 Test
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

# Setup paths
root = Path(__file__).parent.parent
DATA = root/'data'
RESULTS = root/'results'/'hybrid_enhanced'
MODELS = root/'models'/'hybrid_enhanced'
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('HYBRID MODEL WITH ENHANCED FEATURES')
print('Whale-Specific + General Model')
print('=' * 100)

# ============================================================
# LOAD ENHANCED DATA
# ============================================================

print('\n' + '=' * 100)
print('LOADING DATA')
print('=' * 100)

# Check for enhanced data with tiers
enhanced_tier_file = DATA/'processed_data_enhanced_tiers.csv'
if not enhanced_tier_file.exists():
    print('\n❌ Error: Enhanced tier data not found!')
    print(f'   Please run add_engineered_features.py first')
    print(f'   Looking for: {enhanced_tier_file}')
    exit(1)

df = pd.read_csv(enhanced_tier_file)

# Create time index
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

print(f'\n✅ Enhanced data loaded')
print(f'   Records: {len(df):,}')
print(f'   Customers: {df["Customer_Key"].nunique():,}')
print(f'   Features: {len(df.columns)}')

# ============================================================
# DEFINE FEATURES
# ============================================================

# Original features
original_features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Age', 'Distance_From_Prop', 'PD_Program'
]

# New engineered features (SIMPLIFIED - only top 5)
engineered_features = [
    'Theo_Q1_to_Q2_Change',       # 2.80% importance
    'Theo_Q1_to_Q2_Pct_Change',   # 2.60% importance
    'Theo_Per_Visit',             # 2.14% importance
    'Consecutive_Active_Quarters', # 2.60% importance
    'Had_Zero_Theo_Q2'            # 2.64% importance
]

# All features
all_features = original_features + engineered_features
target = 'ActualTheo'

print(f'\n📊 Feature Set (SIMPLIFIED):')
print(f'   Original features: {len(original_features)}')
print(f'   Engineered features: {len(engineered_features)} (high-impact only)')
print(f'   Total features: {len(all_features)}')
print(f'\n   Why only 5 engineered features?')
print(f'   - These contribute 12.8% of total importance')
print(f'   - Remaining 10 features only added 9% (not worth complexity)')
print(f'   - Result: Simpler, faster, easier to explain!')

# ============================================================
# DATA SPLIT: Q1-Q7 TRAIN, Q8 TEST
# ============================================================

print('\n' + '=' * 100)
print('DATA SPLIT')
print('=' * 100)

train_df = df[df['time_index'] <= 7].copy()
test_df = df[df['time_index'] == 8].copy()

print(f'\nTrain (Q1-Q7): {len(train_df):,} records')
print(f'Test (Q8):     {len(test_df):,} records')

# Split by tier
whale_train = train_df[train_df['Customer_Tier'] == 'Whale']
whale_test = test_df[test_df['Customer_Tier'] == 'Whale']

other_train = train_df[train_df['Customer_Tier'] != 'Whale']
other_test = test_df[test_df['Customer_Tier'] != 'Whale']

print(f'\n🐋 Whale Tier:')
print(f'   Train: {len(whale_train):,} records')
print(f'   Test:  {len(whale_test):,} records')

print(f'\n👥 Other Tiers (Low/Mid/High):')
print(f'   Train: {len(other_train):,} records')
print(f'   Test:  {len(other_test):,} records')

# ============================================================
# MODEL 1: WHALE MODEL
# ============================================================

print('\n' + '=' * 100)
print('TRAINING WHALE MODEL')
print('=' * 100)

X_whale_train = whale_train[all_features]
y_whale_train = whale_train[target]
X_whale_test = whale_test[all_features]
y_whale_test = whale_test[target]

print(f'\nWhale Model Configuration:')
print(f'   Training samples: {len(X_whale_train):,}')
print(f'   Test samples: {len(X_whale_test):,}')
print(f'   Features: {len(all_features)}')

whale_model = xgb.XGBRegressor(
    n_estimators=300,
    learning_rate=0.04,
    max_depth=7,
    min_child_weight=2,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.05,
    reg_alpha=0.1,
    reg_lambda=1.0,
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
    'Feature': all_features,
    'Importance': whale_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f'\n   Top 5 Features:')
for idx, row in whale_importance.head(5).iterrows():
    pct = (row['Importance'] / whale_importance['Importance'].sum()) * 100
    print(f'      {row["Feature"]:<30} {pct:>5.1f}%')

# Save model
whale_model_path = MODELS/'whale_model_enhanced.pkl'
joblib.dump(whale_model, whale_model_path)
print(f'\n✅ Whale model saved to: {whale_model_path}')

# ============================================================
# MODEL 2: GENERAL MODEL (for Low/Mid/High)
# ============================================================

print('\n' + '=' * 100)
print('TRAINING GENERAL MODEL (Low/Mid/High Tiers)')
print('=' * 100)

X_other_train = other_train[all_features]
y_other_train = other_train[target]
X_other_test = other_test[all_features]
y_other_test = other_test[target]

print(f'\nGeneral Model Configuration:')
print(f'   Training samples: {len(X_other_train):,}')
print(f'   Test samples: {len(X_other_test):,}')
print(f'   Features: {len(all_features)}')

general_model = xgb.XGBRegressor(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.5,
    reg_lambda=1.5,
    objective='reg:squarederror',
    random_state=42
)

print('\nTraining General model...')
general_model.fit(X_other_train, y_other_train, verbose=False)

# Evaluate
y_other_pred_train = general_model.predict(X_other_train)
y_other_pred_test = general_model.predict(X_other_test)

general_train_r2 = r2_score(y_other_train, y_other_pred_train)
general_train_rmse = np.sqrt(mean_squared_error(y_other_train, y_other_pred_train))
general_test_r2 = r2_score(y_other_test, y_other_pred_test)
general_test_rmse = np.sqrt(mean_squared_error(y_other_test, y_other_pred_test))
general_test_mae = mean_absolute_error(y_other_test, y_other_pred_test)

print(f'\n👥 General Model Performance:')
print(f'   Train R²: {general_train_r2:.4f}, RMSE: ${general_train_rmse:,.2f}')
print(f'   Test R²:  {general_test_r2:.4f}, RMSE: ${general_test_rmse:,.2f}, MAE: ${general_test_mae:,.2f}')

# Feature importance
general_importance = pd.DataFrame({
    'Feature': all_features,
    'Importance': general_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(f'\n   Top 5 Features:')
for idx, row in general_importance.head(5).iterrows():
    pct = (row['Importance'] / general_importance['Importance'].sum()) * 100
    print(f'      {row["Feature"]:<30} {pct:>5.1f}%')

# Save model
general_model_path = MODELS/'general_model_enhanced.pkl'
joblib.dump(general_model, general_model_path)
print(f'\n✅ General model saved to: {general_model_path}')

# ============================================================
# COMBINED HYBRID PERFORMANCE
# ============================================================

print('\n' + '=' * 100)
print('HYBRID MODEL - COMBINED PERFORMANCE')
print('=' * 100)

# Combine predictions
all_actuals = np.concatenate([y_whale_test, y_other_test])
all_predictions = np.concatenate([y_whale_pred_test, y_other_pred_test])
all_tiers = ['Whale'] * len(y_whale_test) + ['Other'] * len(y_other_test)

# Calculate combined metrics
combined_r2 = r2_score(all_actuals, all_predictions)
combined_rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
combined_mae = mean_absolute_error(all_actuals, all_predictions)

print(f'\n🎯 Hybrid Model Performance (Q8 Test):')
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
# COMPARISON WITH BASELINE
# ============================================================

print('\n' + '=' * 100)
print('COMPARISON WITH BASELINE MODELS')
print('=' * 100)

comparison = pd.DataFrame({
    'Approach': [
        'Original Non-Segmented',
        'Original Segmented (Combined)',
        'Enhanced Whale (23 features)',
        'Enhanced General (23 features)',
        'Enhanced Hybrid (23 features)',
        'Simplified Whale (13 features)',
        'Simplified General (13 features)',
        'Simplified Hybrid (13 features)'
    ],
    'Features': [8, 8, 23, 23, 23, len(all_features), len(all_features), len(all_features)],
    'Test R²': [0.6442, 0.6662, 0.6524, 0.3783, 0.6862, whale_test_r2, general_test_r2, combined_r2],
    'Test RMSE': [6772.20, 6559.89, 17436.76, 3877.83, 6360.01, whale_test_rmse, general_test_rmse, combined_rmse],
    'Test Samples': [27408, 27408, 2410, 24998, 27408, len(y_whale_test), len(y_other_test), len(all_actuals)]
})

print('\n' + comparison.to_string(index=False))

# Calculate improvements
r2_improvement_vs_nonseg = ((combined_r2 - 0.6442) / 0.6442) * 100
r2_improvement_vs_seg = ((combined_r2 - 0.6662) / 0.6662) * 100
r2_improvement_vs_enhanced = ((combined_r2 - 0.6862) / 0.6862) * 100
rmse_improvement_vs_nonseg = ((6772.20 - combined_rmse) / 6772.20) * 100
rmse_improvement_vs_seg = ((6559.89 - combined_rmse) / 6559.89) * 100

print(f'\n📈 Improvements:')
print(f'   vs Original Non-Segmented:   R² +{r2_improvement_vs_nonseg:.1f}%, RMSE -{rmse_improvement_vs_nonseg:.1f}%')
print(f'   vs Original Segmented:       R² +{r2_improvement_vs_seg:.1f}%, RMSE -{rmse_improvement_vs_seg:.1f}%')
print(f'   vs Enhanced 23-feature:      R² {r2_improvement_vs_enhanced:+.1f}%, RMSE {((6360.01-combined_rmse)/6360.01)*100:+.1f}%')

# ============================================================
# SAVE RESULTS
# ============================================================

print('\n' + '=' * 100)
print('SAVING RESULTS')
print('=' * 100)

# Save predictions
predictions_df = pd.DataFrame({
    'Customer_Key': np.concatenate([whale_test['Customer_Key'].values, other_test['Customer_Key'].values]),
    'Customer_Tier': all_tiers,
    'Actual': all_actuals,
    'Predicted': all_predictions,
    'Error': all_actuals - all_predictions,
    'Abs_Error': np.abs(all_actuals - all_predictions),
    'Percent_Error': combined_df['Percent_Error'].values
})

predictions_path = RESULTS/'hybrid_predictions_Q8.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f'✅ Predictions saved to: {predictions_path}')

# Save feature importance
whale_importance.to_csv(RESULTS/'whale_feature_importance.csv', index=False)
general_importance.to_csv(RESULTS/'general_feature_importance.csv', index=False)
print(f'✅ Feature importance saved')

# Save comparison
comparison.to_csv(RESULTS/'model_comparison.csv', index=False)
print(f'✅ Comparison saved')

# ============================================================
# SUMMARY
# ============================================================

print('\n' + '=' * 100)
print('🎯 HYBRID MODEL SUMMARY')
print('=' * 100)

print(f'\n📊 Final Performance:')
print(f'   Combined R²:   {combined_r2:.4f}')
print(f'   Combined RMSE: ${combined_rmse:,.2f}')
print(f'   Combined MAE:  ${combined_mae:,.2f}')

print(f'\n🐋 Whale Model (8.8% of customers):')
print(f'   Test R²: {whale_test_r2:.4f}')
print(f'   Test RMSE: ${whale_test_rmse:,.2f}')

print(f'\n👥 General Model (91.2% of customers):')
print(f'   Test R²: {general_test_r2:.4f}')
print(f'   Test RMSE: ${general_test_rmse:,.2f}')

if combined_r2 > 0.6862:
    improvement = ((combined_r2 - 0.6862) / 0.6862) * 100
    print(f'\n✅ IMPROVEMENT: {improvement:.1f}% better than enhanced 23-feature model!')
    print(f'   Achieved with SIMPLER model ({len(all_features)} vs 23 features)')
elif combined_r2 >= 0.68:
    loss = ((0.6862 - combined_r2) / 0.6862) * 100
    print(f'\n✅ EXCELLENT: R² = {combined_r2:.4f} with simplified {len(all_features)}-feature model')
    print(f'   Only {loss:.1f}% loss vs 23-feature model, but MUCH simpler!')
    print(f'   Still {((combined_r2 - 0.6662) / 0.6662) * 100:.1f}% better than original segmented')
elif combined_r2 > 0.6662:
    print(f'\n✅ Better than original segmented (R² = 0.6662)')
    print(f'   Simplified features ({len(all_features)}) work well!')
else:
    print(f'\n⚠️  Performance similar to baseline')
    print(f'   Consider keeping more engineered features')

print(f'\n💡 Key Success Factors:')
print(f'   1. Only {len(engineered_features)} high-impact engineered features')
print(f'   2. Total {len(all_features)} features (vs 23 in complex model)')
print(f'   3. Whale-specific model for high-value customers')
print(f'   4. General model optimized for Low/Mid/High tiers')
print(f'   5. Maximum training data (Q1-Q7)')
print(f'   6. SIMPLER and easier to explain to clients!')

print('\n' + '=' * 100)
