# ============================================================
# MAXIMUM DATA + CUSTOMER SEGMENTATION APPROACH
# Train Q1-Q7, Test Q8, with Tier-Specific Models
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
RESULTS = root/'results'/'maxdata_segmented'
MODELS = root/'models'/'maxdata_segmented'
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('MAXIMUM DATA + CUSTOMER SEGMENTATION APPROACH')
print('Train: Q1-Q7, Test: Q8, with Tier-Specific Models')
print('=' * 100)

# ============================================================
# LOAD DATA WITH CUSTOMER TIERS
# ============================================================

print('\n' + '=' * 100)
print('LOADING DATA')
print('=' * 100)

# Check if customer-level segmentation has been run
tier_file = DATA/'processed_data_customer_tiers.csv'
if not tier_file.exists():
    print('\n❌ Error: Customer tier data not found!')
    print(f'   Please run customer_level_segmentation.py first')
    print(f'   Looking for: {tier_file}')
    exit(1)

df = pd.read_csv(tier_file)

# Create time index
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

print(f'\n✅ Data loaded successfully')
print(f'   Total records: {len(df):,}')
print(f'   Unique customers: {df["Customer_Key"].nunique():,}')
print(f'   Time periods: {sorted(df["time_index"].unique())}')

# ============================================================
# DATA SPLIT: Q1-Q7 TRAIN, Q8 TEST
# ============================================================

print('\n' + '=' * 100)
print('DATA SPLIT - Q1-Q7 TRAIN, Q8 TEST')
print('=' * 100)

train_df = df[df['time_index'] <= 7].copy()
test_df = df[df['time_index'] == 8].copy()

print(f'\nTraining set (Q1-Q7): {len(train_df):,} records')
print(f'Test set (Q8):        {len(test_df):,} records')

# Check tier distribution
print(f'\n📊 Tier Distribution in Training Set (Q1-Q7):')
train_tier_dist = train_df['Customer_Tier'].value_counts().sort_index()
for tier in ['Low', 'Mid', 'High', 'Whale']:
    count = train_tier_dist.get(tier, 0)
    pct = (count / len(train_df)) * 100
    print(f'   {tier:<8} {count:>8,} records ({pct:>5.1f}%)')

print(f'\n📊 Tier Distribution in Test Set (Q8):')
test_tier_dist = test_df['Customer_Tier'].value_counts().sort_index()
for tier in ['Low', 'Mid', 'High', 'Whale']:
    count = test_tier_dist.get(tier, 0)
    pct = (count / len(test_df)) * 100
    print(f'   {tier:<8} {count:>8,} records ({pct:>5.1f}%)')

# Features and target
features = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
            'Q-1 Visits', 'Q-2 Visits',
            'Age', 'Distance_From_Prop', 'PD_Program']
target = 'ActualTheo'

# ============================================================
# TRAIN TIER-SPECIFIC MODELS
# ============================================================

print('\n' + '=' * 100)
print('TRAINING TIER-SPECIFIC MODELS')
print('=' * 100)

tier_order = ['Low', 'Mid', 'High', 'Whale']
tier_models = {}
tier_results = {}

for tier in tier_order:
    print(f'\n{"=" * 100}')
    print(f'TIER: {tier.upper()}')
    print(f'{"=" * 100}')
    
    # Filter data by tier
    train_tier = train_df[train_df['Customer_Tier'] == tier].copy()
    test_tier = test_df[test_df['Customer_Tier'] == tier].copy()
    
    print(f'\nTraining samples (Q1-Q7): {len(train_tier):,}')
    print(f'Test samples (Q8):        {len(test_tier):,}')
    
    if len(test_tier) == 0:
        print(f'⚠️  Warning: No test samples for {tier} tier - skipping')
        continue
    
    # Prepare data
    X_train = train_tier[features]
    y_train = train_tier[target]
    X_test = test_tier[features]
    y_test = test_tier[target]
    
    print(f'\nTarget statistics:')
    print(f'   Train - Mean: ${y_train.mean():,.2f}, Std: ${y_train.std():,.2f}')
    print(f'   Test  - Mean: ${y_test.mean():,.2f}, Std: ${y_test.std():,.2f}')
    
    # Train model
    print(f'\nTraining XGBoost model for {tier} tier...')
    
    model = xgb.XGBRegressor(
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
    
    model.fit(X_train, y_train, verbose=False)
    
    # Predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_pred_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    train_mae = mean_absolute_error(y_train, y_pred_train)
    
    test_r2 = r2_score(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    print(f'\n📊 {tier} Tier Performance:')
    print(f'\n   Training (Q1-Q7):')
    print(f'     R² Score: {train_r2:.4f}')
    print(f'     RMSE: ${train_rmse:,.2f}')
    print(f'     MAE: ${train_mae:,.2f}')
    
    print(f'\n   Test (Q8):')
    print(f'     R² Score: {test_r2:.4f}')
    print(f'     RMSE: ${test_rmse:,.2f}')
    print(f'     MAE: ${test_mae:,.2f}')
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f'\n   Top 3 Features:')
    for idx, row in feature_importance.head(3).iterrows():
        pct = (row['Importance'] / feature_importance['Importance'].sum()) * 100
        print(f'     {row["Feature"]:<20} {pct:>5.1f}%')
    
    # Save model
    model_path = MODELS/f'xgboost_{tier.lower()}_tier.pkl'
    joblib.dump(model, model_path)
    print(f'\n✅ Model saved to: {model_path}')
    
    # Store results
    tier_models[tier] = model
    tier_results[tier] = {
        'train_samples': len(train_tier),
        'test_samples': len(test_tier),
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'predictions': pd.DataFrame({
            'Customer_Key': test_tier['Customer_Key'].values,
            'Actual': y_test.values,
            'Predicted': y_pred_test,
            'Error': y_test.values - y_pred_test,
            'Abs_Error': np.abs(y_test.values - y_pred_test),
            'Percent_Error': np.abs((y_test.values - y_pred_test) / (y_test.values + 1)) * 100
        }),
        'feature_importance': feature_importance
    }

# ============================================================
# OVERALL PERFORMANCE (COMBINED)
# ============================================================

print('\n' + '=' * 100)
print('OVERALL PERFORMANCE - ALL TIERS COMBINED')
print('=' * 100)

# Combine all predictions
all_predictions = []
all_actuals = []
all_tiers = []

for tier in tier_order:
    if tier in tier_results:
        pred_df = tier_results[tier]['predictions']
        all_predictions.extend(pred_df['Predicted'].values)
        all_actuals.extend(pred_df['Actual'].values)
        all_tiers.extend([tier] * len(pred_df))

all_predictions = np.array(all_predictions)
all_actuals = np.array(all_actuals)

# Calculate overall metrics
overall_r2 = r2_score(all_actuals, all_predictions)
overall_rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
overall_mae = mean_absolute_error(all_actuals, all_predictions)

print(f'\n🎯 Overall Test Performance (Q8):')
print(f'   R² Score: {overall_r2:.4f}')
print(f'   RMSE: ${overall_rmse:,.2f}')
print(f'   MAE: ${overall_mae:,.2f}')
print(f'   Total test samples: {len(all_actuals):,}')

# Prediction accuracy breakdown
overall_pred_df = pd.DataFrame({
    'Actual': all_actuals,
    'Predicted': all_predictions,
    'Tier': all_tiers
})

overall_pred_df['Percent_Error'] = np.abs((overall_pred_df['Actual'] - overall_pred_df['Predicted']) / 
                                          (overall_pred_df['Actual'] + 1)) * 100

within_10pct = (overall_pred_df['Percent_Error'] <= 10).sum()
within_20pct = (overall_pred_df['Percent_Error'] <= 20).sum()
within_30pct = (overall_pred_df['Percent_Error'] <= 30).sum()

print(f'\n📊 Prediction Accuracy:')
print(f'   Within 10% error: {within_10pct:,} / {len(overall_pred_df):,} ({within_10pct/len(overall_pred_df)*100:.1f}%)')
print(f'   Within 20% error: {within_20pct:,} / {len(overall_pred_df):,} ({within_20pct/len(overall_pred_df)*100:.1f}%)')
print(f'   Within 30% error: {within_30pct:,} / {len(overall_pred_df):,} ({within_30pct/len(overall_pred_df)*100:.1f}%)')

# ============================================================
# COMPARISON WITH NON-SEGMENTED APPROACH
# ============================================================

print('\n' + '=' * 100)
print('COMPARISON: SEGMENTED vs NON-SEGMENTED MODELS')
print('=' * 100)

comparison_data = {
    'Approach': ['Non-Segmented (All)', 'Segmented (Low)', 'Segmented (Mid)', 
                 'Segmented (High)', 'Segmented (Whale)', 'Segmented (Combined)'],
    'Test R²': [0.6442,  # From xgboost_maxdata.py
                tier_results.get('Low', {}).get('test_r2', 0),
                tier_results.get('Mid', {}).get('test_r2', 0),
                tier_results.get('High', {}).get('test_r2', 0),
                tier_results.get('Whale', {}).get('test_r2', 0),
                overall_r2],
    'Test RMSE': [6772.20,  # From xgboost_maxdata.py
                  tier_results.get('Low', {}).get('test_rmse', 0),
                  tier_results.get('Mid', {}).get('test_rmse', 0),
                  tier_results.get('High', {}).get('test_rmse', 0),
                  tier_results.get('Whale', {}).get('test_rmse', 0),
                  overall_rmse],
    'Test Samples': [27408,
                     tier_results.get('Low', {}).get('test_samples', 0),
                     tier_results.get('Mid', {}).get('test_samples', 0),
                     tier_results.get('High', {}).get('test_samples', 0),
                     tier_results.get('Whale', {}).get('test_samples', 0),
                     len(all_actuals)]
}

comparison_df = pd.DataFrame(comparison_data)
print('\n' + comparison_df.to_string(index=False))

# ============================================================
# SAVE RESULTS
# ============================================================

print('\n' + '=' * 100)
print('SAVING RESULTS')
print('=' * 100)

# Save tier-specific results
for tier in tier_order:
    if tier in tier_results:
        # Predictions
        pred_path = RESULTS/f'{tier.lower()}_tier_predictions_Q8.csv'
        tier_results[tier]['predictions'].to_csv(pred_path, index=False)
        print(f'✅ {tier} tier predictions saved to: {pred_path}')
        
        # Feature importance
        importance_path = RESULTS/f'{tier.lower()}_tier_feature_importance.csv'
        tier_results[tier]['feature_importance'].to_csv(importance_path, index=False)

# Save combined predictions
combined_pred_path = RESULTS/'combined_predictions_Q8.csv'
overall_pred_df.to_csv(combined_pred_path, index=False)
print(f'✅ Combined predictions saved to: {combined_pred_path}')

# Save comparison
comparison_path = RESULTS/'segmented_vs_nonsegmented_comparison.csv'
comparison_df.to_csv(comparison_path, index=False)
print(f'✅ Comparison saved to: {comparison_path}')

# Save tier-specific metrics summary
tier_metrics = []
for tier in tier_order:
    if tier in tier_results:
        tier_metrics.append({
            'Tier': tier,
            'Train_Samples': tier_results[tier]['train_samples'],
            'Test_Samples': tier_results[tier]['test_samples'],
            'Train_R2': tier_results[tier]['train_r2'],
            'Test_R2': tier_results[tier]['test_r2'],
            'Train_RMSE': tier_results[tier]['train_rmse'],
            'Test_RMSE': tier_results[tier]['test_rmse'],
            'Train_MAE': tier_results[tier]['train_mae'],
            'Test_MAE': tier_results[tier]['test_mae']
        })

tier_metrics_df = pd.DataFrame(tier_metrics)
metrics_path = RESULTS/'tier_metrics_summary.csv'
tier_metrics_df.to_csv(metrics_path, index=False)
print(f'✅ Tier metrics summary saved to: {metrics_path}')

# ============================================================
# CREATE VISUALIZATIONS
# ============================================================

print('\n' + '=' * 100)
print('CREATING VISUALIZATIONS')
print('=' * 100)

fig = plt.figure(figsize=(16, 10))

# 1. R² Score by Tier
ax1 = plt.subplot(2, 3, 1)
tiers_with_results = [t for t in tier_order if t in tier_results]
r2_scores = [tier_results[t]['test_r2'] for t in tiers_with_results]
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
bars = ax1.bar(tiers_with_results, r2_scores, color=colors[:len(tiers_with_results)], 
               alpha=0.7, edgecolor='black', linewidth=1.5)
ax1.axhline(y=0.6442, color='red', linestyle='--', linewidth=2, label='Non-Segmented (0.6442)')
ax1.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax1.set_title('Test R² Score by Customer Tier', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 2. RMSE by Tier
ax2 = plt.subplot(2, 3, 2)
rmse_scores = [tier_results[t]['test_rmse'] for t in tiers_with_results]
bars = ax2.bar(tiers_with_results, rmse_scores, color=colors[:len(tiers_with_results)], 
               alpha=0.7, edgecolor='black', linewidth=1.5)
ax2.axhline(y=6772.20, color='red', linestyle='--', linewidth=2, label='Non-Segmented ($6,772)')
ax2.set_ylabel('RMSE ($)', fontsize=11, fontweight='bold')
ax2.set_title('Test RMSE by Customer Tier', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.1f}K'))
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'${height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

# 3. Sample Distribution
ax3 = plt.subplot(2, 3, 3)
test_samples = [tier_results[t]['test_samples'] for t in tiers_with_results]
bars = ax3.bar(tiers_with_results, test_samples, color=colors[:len(tiers_with_results)], 
               alpha=0.7, edgecolor='black', linewidth=1.5)
ax3.set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
ax3.set_title('Test Sample Distribution (Q8)', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height):,}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 4-6. Actual vs Predicted for each tier
for idx, tier in enumerate(tiers_with_results[:3], 4):
    ax = plt.subplot(2, 3, idx)
    pred_df = tier_results[tier]['predictions']
    ax.scatter(pred_df['Actual'], pred_df['Predicted'], alpha=0.5, s=10, color=colors[tier_order.index(tier)])
    
    # Perfect prediction line
    max_val = max(pred_df['Actual'].max(), pred_df['Predicted'].max())
    min_val = min(pred_df['Actual'].min(), pred_df['Predicted'].min())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Theo ($)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Predicted Theo ($)', fontsize=10, fontweight='bold')
    ax.set_title(f'{tier} Tier: Actual vs Predicted\n(R²={tier_results[tier]["test_r2"]:.4f})', 
                 fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

plt.tight_layout()
viz_path = RESULTS/'maxdata_segmented_performance.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
plt.close()

print(f'✅ Visualization saved to: {viz_path}')

# ============================================================
# FINAL SUMMARY
# ============================================================

print('\n' + '=' * 100)
print('🎯 FINAL SUMMARY - MAX DATA + CUSTOMER SEGMENTATION')
print('=' * 100)

print(f'\n📊 Overall Performance (Q8 Test):')
print(f'   R² Score: {overall_r2:.4f}')
print(f'   RMSE: ${overall_rmse:,.2f}')
print(f'   MAE: ${overall_mae:,.2f}')

print(f'\n📊 Individual Tier Performance:')
for tier in tier_order:
    if tier in tier_results:
        r2 = tier_results[tier]['test_r2']
        rmse = tier_results[tier]['test_rmse']
        samples = tier_results[tier]['test_samples']
        print(f'   {tier:<8} R²: {r2:.4f}, RMSE: ${rmse:>8,.2f}, Samples: {samples:>6,}')

print(f'\n🔍 Comparison with Non-Segmented Approach:')
print(f'   Non-Segmented: R² = 0.6442, RMSE = $6,772')
print(f'   Segmented:     R² = {overall_r2:.4f}, RMSE = ${overall_rmse:,.2f}')

if overall_r2 > 0.6442:
    improvement = ((overall_r2 - 0.6442) / 0.6442) * 100
    print(f'   ✅ Segmented approach is BETTER by {improvement:.1f}%!')
elif overall_r2 >= 0.6400:
    print(f'   ≈ Segmented approach is SIMILAR to non-segmented')
else:
    decline = ((0.6442 - overall_r2) / 0.6442) * 100
    print(f'   ⚠️ Non-segmented approach is better by {decline:.1f}%')

print(f'\n💡 KEY INSIGHTS:')
print(f'   1. Training data: Q1-Q7 (87.5% of all quarters)')
print(f'   2. Test data: Q8 only (most recent quarter)')
print(f'   3. Customer-level segmentation (one tier per customer)')
print(f'   4. Tier-specific models allow specialized learning')

print(f'\n📁 Results saved to: {RESULTS}/')
print('=' * 100)
