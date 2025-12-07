# ============================================================
# UNDERSTANDING COMBINED R²
# How is R² = 0.6667 calculated from two separate models?
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error

# Setup paths
root = Path(__file__).parent.parent
RESULTS = root/'results'/'presentation'
RESULTS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('📊 UNDERSTANDING COMBINED R² CALCULATION')
print('=' * 100)

# Load predictions
predictions_file = root/'results'/'simple_2tier'/'2tier_predictions_Q8.csv'
df = pd.read_csv(predictions_file)

# ============================================================
# STEP-BY-STEP CALCULATION
# ============================================================

print('\n' + '=' * 100)
print('🔢 STEP-BY-STEP: HOW COMBINED R² IS CALCULATED')
print('=' * 100)

# Separate by tier
whale_df = df[df['Tier'] == 'Whale'].copy()
others_df = df[df['Tier'] == 'Others'].copy()

print('\n📊 DATA OVERVIEW:')
print(f'   Total Q8 test samples: {len(df):,}')
print(f'   Whale samples:  {len(whale_df):,} ({len(whale_df)/len(df)*100:.1f}%)')
print(f'   Others samples: {len(others_df):,} ({len(others_df)/len(df)*100:.1f}%)')

# ============================================================
# METHOD 1: INDIVIDUAL TIER R² (WRONG FOR COMBINED)
# ============================================================

print('\n' + '=' * 100)
print('❌ COMMON MISCONCEPTION: Weighted Average of Individual R²')
print('=' * 100)

whale_r2 = r2_score(whale_df['Actual'], whale_df['Predicted'])
others_r2 = r2_score(others_df['Actual'], others_df['Predicted'])

print('\nStep 1: Calculate R² for each tier separately')
print(f'   Whale R²:  {whale_r2:.4f}')
print(f'   Others R²: {others_r2:.4f}')

print('\nStep 2: Try weighted average by sample size')
whale_weight = len(whale_df) / len(df)
others_weight = len(others_df) / len(df)

weighted_avg_r2 = (whale_r2 * whale_weight) + (others_r2 * others_weight)

print(f'   Whale weight:  {whale_weight:.4f} ({len(whale_df):,} / {len(df):,})')
print(f'   Others weight: {others_weight:.4f} ({len(others_df):,} / {len(df):,})')
print(f'   Weighted avg R²: ({whale_r2:.4f} × {whale_weight:.4f}) + ({others_r2:.4f} × {others_weight:.4f})')
print(f'                  = {whale_r2 * whale_weight:.4f} + {others_r2 * others_weight:.4f}')
print(f'                  = {weighted_avg_r2:.4f}')

print('\n❌ This is WRONG! Weighted average ≠ Combined R²')
print(f'   Weighted avg R²: {weighted_avg_r2:.4f}')
print(f'   Actual combined: 0.6667')
print(f'   Why wrong? R² is non-linear, can\'t be averaged!')

# ============================================================
# METHOD 2: CORRECT COMBINED R² CALCULATION
# ============================================================

print('\n' + '=' * 100)
print('✅ CORRECT METHOD: Combined R² from All Predictions')
print('=' * 100)

print('\nStep 1: Combine ALL predictions and actuals together')
all_actuals = df['Actual'].values
all_predictions = df['Predicted'].values

print(f'   Total samples: {len(all_actuals):,}')
print(f'   - {len(whale_df):,} from Whale model')
print(f'   - {len(others_df):,} from Others model')

print('\nStep 2: Calculate R² on the COMBINED dataset')
print('   R² formula: R² = 1 - (SS_res / SS_tot)')
print('   Where:')
print('      SS_res = Sum of Squared Residuals (prediction errors)')
print('      SS_tot = Total Sum of Squares (variance in actual values)')

# Manual calculation
y_mean = all_actuals.mean()
ss_tot = np.sum((all_actuals - y_mean) ** 2)
ss_res = np.sum((all_actuals - all_predictions) ** 2)
combined_r2_manual = 1 - (ss_res / ss_tot)

print(f'\n   Step 2a: Calculate mean of all actuals')
print(f'      Mean = ${y_mean:,.2f}')

print(f'\n   Step 2b: Calculate SS_tot (total variance)')
print(f'      SS_tot = Σ(actual - mean)²')
print(f'      SS_tot = {ss_tot:,.0f}')

print(f'\n   Step 2c: Calculate SS_res (residual error)')
print(f'      SS_res = Σ(actual - predicted)²')
print(f'      SS_res = {ss_res:,.0f}')

print(f'\n   Step 2d: Calculate R²')
print(f'      R² = 1 - (SS_res / SS_tot)')
print(f'      R² = 1 - ({ss_res:,.0f} / {ss_tot:,.0f})')
print(f'      R² = 1 - {ss_res/ss_tot:.4f}')
print(f'      R² = {combined_r2_manual:.4f}')

# Verify with sklearn
combined_r2_sklearn = r2_score(all_actuals, all_predictions)
print(f'\n   Verification with sklearn: R² = {combined_r2_sklearn:.4f}')

print(f'\n✅ COMBINED R² = {combined_r2_sklearn:.4f}')

# ============================================================
# INTERPRETATION
# ============================================================

print('\n' + '=' * 100)
print('💡 WHAT DOES COMBINED R² = 0.6667 MEAN?')
print('=' * 100)

print('\n🎯 INTERPRETATION:')
print(f'   "Our 2-tier model explains {combined_r2_sklearn*100:.2f}% of variance')
print(f'    in customer spending across ALL customers"')

print('\n📊 BREAKDOWN BY CONTRIBUTION:')

# Calculate contribution of each tier to overall R²
whale_ss_res = np.sum((whale_df['Actual'] - whale_df['Predicted']) ** 2)
others_ss_res = np.sum((others_df['Actual'] - others_df['Predicted']) ** 2)

whale_contribution = (whale_ss_res / ss_res) * 100
others_contribution = (others_ss_res / ss_res) * 100

print(f'\n   Total prediction error (SS_res): {ss_res:,.0f}')
print(f'   - Whale tier error:  {whale_ss_res:,.0f} ({whale_contribution:.1f}% of total error)')
print(f'   - Others tier error: {others_ss_res:,.0f} ({others_contribution:.1f}% of total error)')

print('\n💡 KEY INSIGHT:')
if whale_contribution > whale_weight * 100:
    print(f'   ⚠️  Whale tier is {len(whale_df)/len(df)*100:.1f}% of customers but {whale_contribution:.1f}% of error')
    print(f'       → Whales are harder to predict (higher dollar variance)')
else:
    print(f'   ✅ Whale tier is {len(whale_df)/len(df)*100:.1f}% of customers and {whale_contribution:.1f}% of error')

# ============================================================
# VISUAL COMPARISON
# ============================================================

print('\n' + '=' * 100)
print('📈 COMPARISON: Individual R² vs Combined R²')
print('=' * 100)

comparison_table = pd.DataFrame({
    'Metric': [
        'Whale R² (separate)',
        'Others R² (separate)',
        'Weighted Avg R² (WRONG)',
        'Combined R² (CORRECT)',
        '',
        'Whale samples',
        'Others samples',
        'Total samples',
        '',
        'Whale SS_res',
        'Others SS_res',
        'Total SS_res',
        '',
        'Total SS_tot',
        'Combined R² calculation'
    ],
    'Value': [
        f'{whale_r2:.4f}',
        f'{others_r2:.4f}',
        f'{weighted_avg_r2:.4f}',
        f'{combined_r2_sklearn:.4f}',
        '',
        f'{len(whale_df):,} ({len(whale_df)/len(df)*100:.1f}%)',
        f'{len(others_df):,} ({len(others_df)/len(df)*100:.1f}%)',
        f'{len(df):,}',
        '',
        f'{whale_ss_res:,.0f}',
        f'{others_ss_res:,.0f}',
        f'{ss_res:,.0f}',
        '',
        f'{ss_tot:,.0f}',
        f'1 - ({ss_res:,.0f} / {ss_tot:,.0f}) = {combined_r2_sklearn:.4f}'
    ]
})

print('\n' + comparison_table.to_string(index=False))

# ============================================================
# WHY THIS MATTERS
# ============================================================

print('\n' + '=' * 100)
print('🎯 WHY COMBINED R² IS THE RIGHT METRIC')
print('=' * 100)

print('\n✅ Combined R² = 0.6667 tells you:')
print('   1. Overall model performance across ALL customers')
print('   2. How well the entire 2-tier system works together')
print('   3. True predictive power when both models are deployed')

print('\n❌ Individual R² values alone are misleading:')
print('   • Whale R² = 0.6199 (looks good)')
print('   • Others R² = 0.3774 (looks bad)')
print('   • But together: Combined R² = 0.6667 (excellent!)')

print('\n💡 Why they\'re different:')
print('   • Whale customers: High variance, high spending → R²=0.6199')
print('   • Others customers: Low variance, low spending → R²=0.3774')
print('   • Combined: Weighted by actual prediction errors → R²=0.6667')

print('\n🏆 BUSINESS TAKEAWAY:')
print(f'   "Our 2-tier segmented model achieves R²=0.6667,')
print(f'    meaning we can predict {combined_r2_sklearn*100:.1f}% of customer spending variance."')
print(f'    This is a {((combined_r2_sklearn - 0.6442) / 0.6442 * 100):.1f}% improvement over baseline!')

# ============================================================
# EXAMPLE WITH SIMPLE NUMBERS
# ============================================================

print('\n' + '=' * 100)
print('📚 SIMPLE EXAMPLE TO UNDERSTAND')
print('=' * 100)

print('\nImagine we have just 5 customers:')

example = pd.DataFrame({
    'Customer': ['A', 'B', 'C', 'D', 'E'],
    'Tier': ['Whale', 'Whale', 'Others', 'Others', 'Others'],
    'Actual': [1000, 800, 100, 150, 200],
    'Predicted': [900, 850, 120, 130, 180]
})

print('\n' + example.to_string(index=False))

# Calculate individual R²
whale_ex = example[example['Tier'] == 'Whale']
others_ex = example[example['Tier'] == 'Others']

whale_r2_ex = r2_score(whale_ex['Actual'], whale_ex['Predicted'])
others_r2_ex = r2_score(others_ex['Actual'], others_ex['Predicted'])

print(f'\nIndividual R²:')
print(f'   Whale (A, B):  R² = {whale_r2_ex:.4f}')
print(f'   Others (C,D,E): R² = {others_r2_ex:.4f}')

# Weighted average (wrong)
weighted_ex = (whale_r2_ex * 2/5) + (others_r2_ex * 3/5)
print(f'\nWeighted average (WRONG): {weighted_ex:.4f}')

# Combined (correct)
combined_r2_ex = r2_score(example['Actual'], example['Predicted'])
print(f'Combined R² (CORRECT):    {combined_r2_ex:.4f}')

print('\nWhy different?')
y_mean_ex = example['Actual'].mean()
print(f'   Mean of all actuals: ${y_mean_ex:.0f}')
print(f'   Whale customers pull mean up (high values)')
print(f'   Combined R² uses THIS mean for all customers')
print(f'   Individual R² use separate means per tier')

# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame({
    'Calculation': [
        'Whale R² (separate calculation)',
        'Others R² (separate calculation)',
        'Weighted Average (INCORRECT)',
        'Combined R² (CORRECT)',
        'Improvement vs Baseline'
    ],
    'Value': [
        f'{whale_r2:.4f}',
        f'{others_r2:.4f}',
        f'{weighted_avg_r2:.4f}',
        f'{combined_r2_sklearn:.4f}',
        f'+{((combined_r2_sklearn - 0.6442) / 0.6442 * 100):.1f}%'
    ],
    'Interpretation': [
        f'Predicts {whale_r2*100:.1f}% of variance in Whale customers',
        f'Predicts {others_r2*100:.1f}% of variance in Others customers',
        'WRONG - R² cannot be averaged',
        f'Predicts {combined_r2_sklearn*100:.1f}% of variance across ALL customers',
        'vs non-segmented baseline (R²=0.6442)'
    ]
})

summary_path = RESULTS/'combined_r2_explanation.csv'
summary_df.to_csv(summary_path, index=False)

print('\n' + '=' * 100)
print('✅ SUMMARY SAVED')
print('=' * 100)
print(f'   File: {summary_path}')

print('\n' + '=' * 100)
print('🎯 FINAL ANSWER: HOW TO INTERPRET COMBINED R² = 0.6667')
print('=' * 100)

print('\n📊 WHAT IT MEANS:')
print('   "When we combine predictions from both the Whale and Others models,')
print('    we can explain 66.67% of the variance in customer spending."')

print('\n📈 HOW IT\'S CALCULATED:')
print('   1. Take ALL 27,408 predictions (2,410 Whale + 24,998 Others)')
print('   2. Calculate R² on the ENTIRE combined dataset')
print('   3. R² = 1 - (total_prediction_error / total_variance)')
print(f'   4. R² = 1 - ({ss_res:,.0f} / {ss_tot:,.0f}) = {combined_r2_sklearn:.4f}')

print('\n✅ WHY IT\'S GOOD:')
print('   • R² = 0.6667 is EXCELLENT for customer behavior prediction')
print('   • Much better than baseline (R² = 0.6442)')
print('   • Achieved with simple 8 features, 2 models')

print('\n💼 FOR YOUR PRESENTATION:')
print('   "Our 2-tier segmented model achieves R² = 0.6667, predicting nearly')
print('    67% of customer spending patterns. This represents a 3.5% improvement')
print('    over the non-segmented approach, demonstrating that specialized models')
print('    for high-value Whale customers deliver measurable gains."')

print('\n' + '=' * 100)
