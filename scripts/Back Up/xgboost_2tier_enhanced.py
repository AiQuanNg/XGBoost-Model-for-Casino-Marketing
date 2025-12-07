# ============================================================
# 2-TIER MODEL WITH 5 ENGINEERED FEATURES
# Apply the 5 high-impact features to improve 2-tier segmented model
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
RESULTS = root/'results'/'2tier_enhanced'
MODELS = root/'models'/'2tier_enhanced'
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('🚀 2-TIER SEGMENTED MODEL WITH 5 ENGINEERED FEATURES')
print('=' * 100)

# ============================================================
# LOAD DATA
# ============================================================

print('\n' + '=' * 100)
print('📊 LOADING DATA')
print('=' * 100)

# Check if enhanced data exists, if not create features
enhanced_file = DATA/'processed_data_enhanced_tiers.csv'

if not enhanced_file.exists():
    print(f'\n⚠️  Enhanced data not found. Creating engineered features...')
    import subprocess
    result = subprocess.run(['python', 'scripts/add_engineered_features.py'], 
                          capture_output=True, text=True, cwd=root)
    print(result.stdout)

df = pd.read_csv(enhanced_file)

print(f'\n✅ Data loaded successfully')
print(f'   Total records: {len(df):,}')
print(f'   Unique customers: {df["Customer_Key"].nunique():,}')

# ============================================================
# FEATURE DEFINITIONS
# ============================================================

print('\n' + '=' * 100)
print('📋 FEATURE DEFINITIONS')
print('=' * 100)

original_features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Age', 'Distance_From_Prop', 'PD_Program'
]

engineered_features = [
    'Theo_Q1_to_Q2_Change',      # Dollar change from Q-2 to Q-1
    'Theo_Q1_to_Q2_Pct_Change',  # Percentage change
    'Theo_Per_Visit',             # Theo efficiency ($/visit)
    'Consecutive_Active_Quarters', # Customer engagement
    'Had_Zero_Theo_Q2'            # Inactivity flag
]

all_features = original_features + engineered_features
target = 'ActualTheo'

print(f'\n📊 Original Features (8):')
for i, feat in enumerate(original_features, 1):
    print(f'   {i}. {feat}')

print(f'\n✨ Engineered Features (5):')
for i, feat in enumerate(engineered_features, 1):
    print(f'   {i}. {feat}')

print(f'\n🎯 Total Features: {len(all_features)} (8 original + 5 engineered)')

# ============================================================
# CREATE SIMPLIFIED 2-TIER SEGMENTATION
# ============================================================

print('\n' + '=' * 100)
print('🎯 CREATING 2-TIER SEGMENTATION')
print('=' * 100)

# Simplify Customer_Tier to Whale vs Others
df['Simple_Tier'] = df['Customer_Tier'].apply(
    lambda x: 'Whale' if x == 'Whale' else 'Others'
)

print(f'\n📊 Tier Distribution:')
for tier in ['Whale', 'Others']:
    count = (df['Simple_Tier'] == tier).sum()
    pct = (count / len(df)) * 100
    customers = df[df['Simple_Tier'] == tier]['Customer_Key'].nunique()
    print(f'   {tier:<8} {count:>8,} records ({pct:>5.1f}%) - {customers:,} customers')

# ============================================================
# DATA SPLIT: Q1-Q7 TRAIN, Q8 TEST
# ============================================================

print('\n' + '=' * 100)
print('📅 DATA SPLIT - Q1-Q7 TRAIN, Q8 TEST')
print('=' * 100)

# Create time index
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

train_df = df[df['time_index'] <= 7].copy()
test_df = df[df['time_index'] == 8].copy()

print(f'\nTrain (Q1-Q7): {len(train_df):,} records')
print(f'Test (Q8):     {len(test_df):,} records')

# Split by tier
whale_train = train_df[train_df['Simple_Tier'] == 'Whale']
whale_test = test_df[test_df['Simple_Tier'] == 'Whale']

others_train = train_df[train_df['Simple_Tier'] == 'Others']
others_test = test_df[test_df['Simple_Tier'] == 'Others']

print(f'\n🐋 Whale Tier:')
print(f'   Train: {len(whale_train):,} records')
print(f'   Test:  {len(whale_test):,} records')

print(f'\n👥 Others Tier:')
print(f'   Train: {len(others_train):,} records')
print(f'   Test:  {len(others_test):,} records')

# ============================================================
# MODEL 1: WHALE MODEL WITH 13 FEATURES
# ============================================================

print('\n' + '=' * 100)
print('🐋 TRAINING WHALE MODEL (13 FEATURES)')
print('=' * 100)

X_whale_train = whale_train[all_features]
y_whale_train = whale_train[target]
X_whale_test = whale_test[all_features]
y_whale_test = whale_test[target]

print(f'\nWhale Model Configuration:')
print(f'   Training samples: {len(X_whale_train):,}')
print(f'   Test samples: {len(X_whale_test):,}')
print(f'   Features: {len(all_features)} (8 original + 5 engineered)')
print(f'   Mean target (train): ${y_whale_train.mean():,.2f}')
print(f'   Std target (train): ${y_whale_train.std():,.2f}')

# Whale model with hyperparameters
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
    'Importance': whale_model.feature_importances_,
    'Type': ['Original']*8 + ['Engineered']*5
}).sort_values('Importance', ascending=False)

print(f'\n   Top 10 Features:')
for idx, row in whale_importance.head(10).iterrows():
    pct = (row['Importance'] / whale_importance['Importance'].sum()) * 100
    feat_type = '✨' if row['Type'] == 'Engineered' else '  '
    print(f'   {feat_type} {row["Feature"]:<30} {pct:>5.1f}% ({row["Type"]})')

# Save model
whale_model_path = MODELS/'whale_model_enhanced.pkl'
joblib.dump(whale_model, whale_model_path)
print(f'\n✅ Whale model saved to: {whale_model_path}')

# ============================================================
# MODEL 2: OTHERS MODEL WITH 13 FEATURES
# ============================================================

print('\n' + '=' * 100)
print('👥 TRAINING OTHERS MODEL (13 FEATURES)')
print('=' * 100)

X_others_train = others_train[all_features]
y_others_train = others_train[target]
X_others_test = others_test[all_features]
y_others_test = others_test[target]

print(f'\nOthers Model Configuration:')
print(f'   Training samples: {len(X_others_train):,}')
print(f'   Test samples: {len(X_others_test):,}')
print(f'   Features: {len(all_features)} (8 original + 5 engineered)')
print(f'   Mean target (train): ${y_others_train.mean():,.2f}')
print(f'   Std target (train): ${y_others_train.std():,.2f}')

# Others model with hyperparameters
others_model = xgb.XGBRegressor(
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
    'Feature': all_features,
    'Importance': others_model.feature_importances_,
    'Type': ['Original']*8 + ['Engineered']*5
}).sort_values('Importance', ascending=False)

print(f'\n   Top 10 Features:')
for idx, row in others_importance.head(10).iterrows():
    pct = (row['Importance'] / others_importance['Importance'].sum()) * 100
    feat_type = '✨' if row['Type'] == 'Engineered' else '  '
    print(f'   {feat_type} {row["Feature"]:<30} {pct:>5.1f}% ({row["Type"]})')

# Save model
others_model_path = MODELS/'others_model_enhanced.pkl'
joblib.dump(others_model, others_model_path)
print(f'\n✅ Others model saved to: {others_model_path}')

# ============================================================
# COMBINED PERFORMANCE
# ============================================================

print('\n' + '=' * 100)
print('🎯 COMBINED 2-TIER ENHANCED MODEL PERFORMANCE')
print('=' * 100)

# Combine predictions
all_actuals = np.concatenate([y_whale_test, y_others_test])
all_predictions = np.concatenate([y_whale_pred_test, y_others_pred_test])
all_tiers = ['Whale'] * len(y_whale_test) + ['Others'] * len(y_others_test)

# Calculate combined metrics
combined_r2 = r2_score(all_actuals, all_predictions)
combined_rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
combined_mae = mean_absolute_error(all_actuals, all_predictions)

print(f'\n🎯 Combined Performance (Q8 Test):')
print(f'   Combined R²:   {combined_r2:.4f}')
print(f'   Combined RMSE: ${combined_rmse:,.2f}')
print(f'   Combined MAE:  ${combined_mae:,.2f}')
print(f'   Total samples: {len(all_actuals):,}')

# ============================================================
# COMPARISON WITH BASELINE 2-TIER (8 FEATURES)
# ============================================================

print('\n' + '=' * 100)
print('📊 COMPARISON: 2-TIER (8 FEATURES) vs 2-TIER ENHANCED (13 FEATURES)')
print('=' * 100)

# Known metrics from simple 2-tier model
baseline_2tier_r2 = 0.6667
baseline_2tier_rmse = 6555.06
baseline_2tier_mae = 2768.50

comparison = pd.DataFrame({
    'Metric': [
        'Test R²',
        'Test RMSE',
        'Test MAE',
        'Features',
        'Whale R²',
        'Others R²',
        'Combined R²'
    ],
    '2-Tier (8 features)': [
        f'{baseline_2tier_r2:.4f}',
        f'${baseline_2tier_rmse:,.2f}',
        f'${baseline_2tier_mae:,.2f}',
        '8 (original only)',
        '0.6199',
        '0.3774',
        f'{baseline_2tier_r2:.4f}'
    ],
    '2-Tier Enhanced (13 features)': [
        f'{combined_r2:.4f}',
        f'${combined_rmse:,.2f}',
        f'${combined_mae:,.2f}',
        '13 (8 original + 5 engineered)',
        f'{whale_test_r2:.4f}',
        f'{others_test_r2:.4f}',
        f'{combined_r2:.4f}'
    ],
    'Improvement': [
        f'{combined_r2 - baseline_2tier_r2:+.4f} ({((combined_r2 - baseline_2tier_r2) / baseline_2tier_r2 * 100):+.1f}%)',
        f'${combined_rmse - baseline_2tier_rmse:+.2f} ({((combined_rmse - baseline_2tier_rmse) / baseline_2tier_rmse * 100):+.1f}%)',
        f'${combined_mae - baseline_2tier_mae:+.2f} ({((combined_mae - baseline_2tier_mae) / baseline_2tier_mae * 100):+.1f}%)',
        '+5 features',
        f'{whale_test_r2 - 0.6199:+.4f}',
        f'{others_test_r2 - 0.3774:+.4f}',
        f'{combined_r2 - baseline_2tier_r2:+.4f}'
    ]
})

print('\n' + comparison.to_string(index=False))

# ============================================================
# COMPREHENSIVE MODEL COMPARISON
# ============================================================

print('\n' + '=' * 100)
print('📈 COMPREHENSIVE MODEL COMPARISON')
print('=' * 100)

all_models = pd.DataFrame({
    'Model': [
        'Baseline (Q1-Q5, 8 feat)',
        'Max Data (Q1-Q7, 8 feat)',
        '2-Tier Simple (Q1-Q7, 8 feat)',
        '2-Tier Enhanced (Q1-Q7, 13 feat)'
    ],
    'Features': [8, 8, 8, 13],
    'Models': [1, 1, 2, 2],
    'Test R²': [0.5821, 0.6442, baseline_2tier_r2, combined_r2],
    'Test RMSE': [7561.47, 6772.20, baseline_2tier_rmse, combined_rmse],
    'R² vs Baseline': [
        '0.0%',
        f'+{((0.6442 - 0.5821) / 0.5821 * 100):.1f}%',
        f'+{((baseline_2tier_r2 - 0.5821) / 0.5821 * 100):.1f}%',
        f'+{((combined_r2 - 0.5821) / 0.5821 * 100):.1f}%'
    ],
    'Complexity': ['Simple', 'Simple', 'Simple', 'Moderate']
})

print('\n' + all_models.to_string(index=False))

# Calculate cumulative improvements
print(f'\n💡 CUMULATIVE IMPROVEMENTS FROM BASELINE:')
print(f'   Step 1 (Max Data):       +{((0.6442 - 0.5821) / 0.5821 * 100):.1f}% R²')
print(f'   Step 2 (2-Tier):         +{((baseline_2tier_r2 - 0.6442) / 0.6442 * 100):.1f}% R² (additional)')
print(f'   Step 3 (5 Features):     +{((combined_r2 - baseline_2tier_r2) / baseline_2tier_r2 * 100):.1f}% R² (additional)')
print(f'   TOTAL: +{((combined_r2 - 0.5821) / 0.5821 * 100):.1f}% R² improvement over baseline!')

# ============================================================
# FEATURE IMPORTANCE ANALYSIS
# ============================================================

print('\n' + '=' * 100)
print('📊 FEATURE IMPORTANCE ANALYSIS')
print('=' * 100)

# Calculate average importance across both models (weighted by samples)
whale_weight = len(whale_test) / len(test_df)
others_weight = len(others_test) / len(test_df)

combined_importance = pd.DataFrame({
    'Feature': all_features,
    'Type': ['Original']*8 + ['Engineered']*5,
    'Whale_Importance': whale_importance.set_index('Feature').loc[all_features, 'Importance'].values,
    'Others_Importance': others_importance.set_index('Feature').loc[all_features, 'Importance'].values
})

combined_importance['Weighted_Avg'] = (
    combined_importance['Whale_Importance'] * whale_weight +
    combined_importance['Others_Importance'] * others_weight
)

combined_importance = combined_importance.sort_values('Weighted_Avg', ascending=False)

print(f'\n📊 Combined Feature Importance (weighted by tier size):')
print(f'\n   Rank | Feature                        | Type       | Importance')
print(f'   -----|--------------------------------|------------|------------')
for i, (idx, row) in enumerate(combined_importance.iterrows(), 1):
    pct = (row['Weighted_Avg'] / combined_importance['Weighted_Avg'].sum()) * 100
    feat_marker = '✨' if row['Type'] == 'Engineered' else '  '
    print(f'   {i:>4} | {feat_marker} {row["Feature"]:<28} | {row["Type"]:<10} | {pct:>5.1f}%')

# Calculate engineered features contribution
orig_importance = combined_importance[combined_importance['Type'] == 'Original']['Weighted_Avg'].sum()
eng_importance = combined_importance[combined_importance['Type'] == 'Engineered']['Weighted_Avg'].sum()
total_importance = combined_importance['Weighted_Avg'].sum()

print(f'\n💡 FEATURE TYPE BREAKDOWN:')
print(f'   Original features (8):    {orig_importance/total_importance*100:.1f}% total importance')
print(f'   Engineered features (5):  {eng_importance/total_importance*100:.1f}% total importance')
print(f'   Engineered features contribute {eng_importance/total_importance*100:.1f}% with only 5 features!')

# ============================================================
# SAVE RESULTS
# ============================================================

print('\n' + '=' * 100)
print('💾 SAVING RESULTS')
print('=' * 100)

# Save predictions
predictions_df = pd.DataFrame({
    'Customer_Key': np.concatenate([whale_test['Customer_Key'].values, others_test['Customer_Key'].values]),
    'Tier': all_tiers,
    'Actual': all_actuals,
    'Predicted': all_predictions,
    'Error': all_actuals - all_predictions,
    'Abs_Error': np.abs(all_actuals - all_predictions),
    'Percent_Error': np.abs((all_actuals - all_predictions) / (all_actuals + 1)) * 100
})

predictions_path = RESULTS/'predictions_Q8.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f'✅ Predictions saved to: {predictions_path}')

# Save feature importance
whale_importance.to_csv(RESULTS/'whale_feature_importance.csv', index=False)
others_importance.to_csv(RESULTS/'others_feature_importance.csv', index=False)
combined_importance.to_csv(RESULTS/'combined_feature_importance.csv', index=False)
print(f'✅ Feature importance saved')

# Save comparison
comparison.to_csv(RESULTS/'model_comparison.csv', index=False)
all_models.to_csv(RESULTS/'comprehensive_comparison.csv', index=False)
print(f'✅ Comparison data saved')

# ============================================================
# VISUALIZATION
# ============================================================

print('\n' + '=' * 100)
print('📊 CREATING VISUALIZATIONS')
print('=' * 100)

fig = plt.figure(figsize=(18, 12))

# 1. Model Performance Comparison
ax1 = plt.subplot(2, 3, 1)
models_viz = ['Baseline\n(8 feat)', 'Max Data\n(8 feat)', '2-Tier\n(8 feat)', '2-Tier+Eng\n(13 feat)']
r2_values = [0.5821, 0.6442, baseline_2tier_r2, combined_r2]
colors = ['#E74C3C', '#F39C12', '#27AE60', '#9B59B6']
bars = ax1.bar(models_viz, r2_values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
ax1.set_title('Model Evolution - R² Performance', fontsize=13, fontweight='bold')
ax1.set_ylim([0.55, 0.7])
ax1.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, r2_values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 2. RMSE Comparison
ax2 = plt.subplot(2, 3, 2)
rmse_values = [7561.47, 6772.20, baseline_2tier_rmse, combined_rmse]
bars = ax2.bar(models_viz, rmse_values, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax2.set_ylabel('RMSE ($)', fontsize=12, fontweight='bold')
ax2.set_title('Model Evolution - RMSE Reduction', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.1f}K'))
for bar, val in zip(bars, rmse_values):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'${val:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 3. Tier-Specific R² Comparison
ax3 = plt.subplot(2, 3, 3)
tiers = ['Whale', 'Others']
r2_8feat = [0.6199, 0.3774]
r2_13feat = [whale_test_r2, others_test_r2]
x = np.arange(len(tiers))
width = 0.35
bars1 = ax3.bar(x - width/2, r2_8feat, width, label='8 features', color='#27AE60', alpha=0.8, edgecolor='black')
bars2 = ax3.bar(x + width/2, r2_13feat, width, label='13 features', color='#9B59B6', alpha=0.8, edgecolor='black')
ax3.set_ylabel('R² Score', fontsize=11, fontweight='bold')
ax3.set_title('Tier Performance: 8 vs 13 Features', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(tiers)
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, axis='y')
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 4. Feature Importance - Top 10
ax4 = plt.subplot(2, 3, 4)
top10 = combined_importance.head(10).copy()
top10_pct = (top10['Weighted_Avg'] / combined_importance['Weighted_Avg'].sum()) * 100
colors_feat = ['#9B59B6' if t == 'Engineered' else '#3498DB' for t in top10['Type']]
bars = ax4.barh(range(len(top10)), top10_pct, color=colors_feat, alpha=0.8, edgecolor='black')
ax4.set_yticks(range(len(top10)))
ax4.set_yticklabels(top10['Feature'], fontsize=9)
ax4.set_xlabel('Importance (%)', fontsize=10, fontweight='bold')
ax4.set_title('Top 10 Features by Importance', fontsize=11, fontweight='bold')
ax4.invert_yaxis()
ax4.grid(True, alpha=0.3, axis='x')
# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#3498DB', edgecolor='black', label='Original'),
    Patch(facecolor='#9B59B6', edgecolor='black', label='Engineered')
]
ax4.legend(handles=legend_elements, fontsize=9, loc='lower right')

# 5. Feature Type Contribution
ax5 = plt.subplot(2, 3, 5)
feat_types = ['Original\n(8 features)', 'Engineered\n(5 features)']
feat_importance = [orig_importance/total_importance*100, eng_importance/total_importance*100]
colors_pie = ['#3498DB', '#9B59B6']
bars = ax5.bar(feat_types, feat_importance, color=colors_pie, alpha=0.8, edgecolor='black', linewidth=2)
ax5.set_ylabel('Total Importance (%)', fontsize=11, fontweight='bold')
ax5.set_title('Feature Type Contribution', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, feat_importance):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

# 6. Improvement Summary
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
improvement_r2 = ((combined_r2 - baseline_2tier_r2) / baseline_2tier_r2) * 100
improvement_rmse = ((baseline_2tier_rmse - combined_rmse) / baseline_2tier_rmse) * 100

summary_text = f'''
2-TIER ENHANCED RESULTS

Performance:
• R² = {combined_r2:.4f}
• RMSE = ${combined_rmse:,.2f}
• MAE = ${combined_mae:,.2f}

vs 2-Tier Simple (8 feat):
• R²:   {improvement_r2:+.2f}%
• RMSE: {improvement_rmse:+.2f}%

vs Baseline:
• R²:   +{((combined_r2 - 0.5821) / 0.5821 * 100):.1f}%
• RMSE: -{((7561.47 - combined_rmse) / 7561.47 * 100):.1f}%

Features:
• 8 Original: {orig_importance/total_importance*100:.1f}%
• 5 Engineered: {eng_importance/total_importance*100:.1f}%
'''

ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes,
         fontsize=11, verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='#F3E5F5', edgecolor='#9B59B6', linewidth=2))

plt.suptitle('2-Tier Model with 5 Engineered Features: Comprehensive Analysis',
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.99])

viz_path = RESULTS/'2tier_enhanced_analysis.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
plt.close()

print(f'✅ Visualization saved to: {viz_path}')

# ============================================================
# FINAL SUMMARY
# ============================================================

print('\n' + '=' * 100)
print('🎯 FINAL SUMMARY - 2-TIER ENHANCED MODEL')
print('=' * 100)

print(f'\n📊 PERFORMANCE:')
print(f'   Combined R²:   {combined_r2:.4f}')
print(f'   Combined RMSE: ${combined_rmse:,.2f}')
print(f'   Combined MAE:  ${combined_mae:,.2f}')

print(f'\n🐋 Whale Tier:')
print(f'   R²: {whale_test_r2:.4f}, RMSE: ${whale_test_rmse:,.2f}')
print(f'   Samples: {len(whale_test):,}')

print(f'\n👥 Others Tier:')
print(f'   R²: {others_test_r2:.4f}, RMSE: ${others_test_rmse:,.2f}')
print(f'   Samples: {len(others_test):,}')

print(f'\n📈 IMPROVEMENT vs 2-Tier Simple (8 features):')
print(f'   R²:   {improvement_r2:+.2f}%')
print(f'   RMSE: {improvement_rmse:+.2f}%')

print(f'\n📈 IMPROVEMENT vs Baseline:')
print(f'   R²:   +{((combined_r2 - 0.5821) / 0.5821 * 100):.1f}%')
print(f'   RMSE: -{((7561.47 - combined_rmse) / 7561.47 * 100):.1f}%')

print(f'\n✨ ENGINEERED FEATURES CONTRIBUTION:')
print(f'   5 engineered features contribute {eng_importance/total_importance*100:.1f}% of total importance')
print(f'   Top engineered features:')
for idx, row in combined_importance[combined_importance['Type'] == 'Engineered'].head(5).iterrows():
    pct = (row['Weighted_Avg'] / combined_importance['Weighted_Avg'].sum()) * 100
    print(f'      • {row["Feature"]:<30} {pct:>5.1f}%')

print('\n' + '=' * 100)
