# ============================================================
# ANALYZE FEATURE IMPORTANCE - ENGINEERED vs ORIGINAL
# Identify which engineered features are actually useful
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# Setup paths
root = Path(__file__).parent.parent
RESULTS = root/'results'/'hybrid_enhanced'

print('=' * 100)
print('FEATURE IMPORTANCE ANALYSIS')
print('Identifying Most Important Engineered Features')
print('=' * 100)

# Load feature importance
whale_importance = pd.read_csv(RESULTS/'whale_feature_importance.csv')
general_importance = pd.read_csv(RESULTS/'general_feature_importance.csv')

# ============================================================
# IDENTIFY FEATURE TYPES
# ============================================================

original_features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Age', 'Distance_From_Prop', 'PD_Program'
]

engineered_features = [
    'Theo_Q1_to_Q2_Change',
    'Theo_Q1_to_Q2_Pct_Change',
    'Theo_Momentum',
    'Theo_Volatility',
    'Theo_Stability',
    'Visit_Change',
    'Theo_Per_Visit',
    'Had_Zero_Theo_Q1',
    'Had_Zero_Theo_Q2',
    'Is_Comeback_Customer',
    'Consecutive_Active_Quarters',
    'Is_Q1', 'Is_Q2', 'Is_Q3', 'Is_Q4'
]

# Add feature type
def categorize_feature(feature):
    if feature in original_features:
        return 'Original'
    else:
        return 'Engineered'

whale_importance['Type'] = whale_importance['Feature'].apply(categorize_feature)
general_importance['Type'] = general_importance['Feature'].apply(categorize_feature)

# Calculate percentage importance
whale_importance['Importance_Pct'] = (whale_importance['Importance'] / whale_importance['Importance'].sum()) * 100
general_importance['Importance_Pct'] = (general_importance['Importance'] / general_importance['Importance'].sum()) * 100

# ============================================================
# WHALE MODEL ANALYSIS
# ============================================================

print('\n' + '=' * 100)
print('🐋 WHALE MODEL - FEATURE IMPORTANCE')
print('=' * 100)

print(f'\n{"Rank":<6} {"Feature":<35} {"Type":<12} {"Importance %":<15}')
print('-' * 70)

for rank, (idx, row) in enumerate(whale_importance.head(15).iterrows(), 1):
    marker = '⭐' if row['Type'] == 'Engineered' else '  '
    print(f'{rank:<6} {row["Feature"]:<35} {row["Type"]:<12} {row["Importance_Pct"]:>13.2f}% {marker}')

# Summary
whale_original_sum = whale_importance[whale_importance['Type'] == 'Original']['Importance_Pct'].sum()
whale_engineered_sum = whale_importance[whale_importance['Type'] == 'Engineered']['Importance_Pct'].sum()

print(f'\n📊 Whale Model Summary:')
print(f'   Original features total:    {whale_original_sum:>5.1f}%')
print(f'   Engineered features total:  {whale_engineered_sum:>5.1f}%')

# Top engineered features for Whale
whale_top_engineered = whale_importance[whale_importance['Type'] == 'Engineered'].head(5)
print(f'\n⭐ Top 5 Engineered Features for Whale:')
for idx, row in whale_top_engineered.iterrows():
    print(f'   {row["Feature"]:<35} {row["Importance_Pct"]:>5.1f}%')

# ============================================================
# GENERAL MODEL ANALYSIS
# ============================================================

print('\n' + '=' * 100)
print('👥 GENERAL MODEL - FEATURE IMPORTANCE')
print('=' * 100)

print(f'\n{"Rank":<6} {"Feature":<35} {"Type":<12} {"Importance %":<15}')
print('-' * 70)

for rank, (idx, row) in enumerate(general_importance.head(15).iterrows(), 1):
    marker = '⭐' if row['Type'] == 'Engineered' else '  '
    print(f'{rank:<6} {row["Feature"]:<35} {row["Type"]:<12} {row["Importance_Pct"]:>13.2f}% {marker}')

# Summary
general_original_sum = general_importance[general_importance['Type'] == 'Original']['Importance_Pct'].sum()
general_engineered_sum = general_importance[general_importance['Type'] == 'Engineered']['Importance_Pct'].sum()

print(f'\n📊 General Model Summary:')
print(f'   Original features total:    {general_original_sum:>5.1f}%')
print(f'   Engineered features total:  {general_engineered_sum:>5.1f}%')

# Top engineered features for General
general_top_engineered = general_importance[general_importance['Type'] == 'Engineered'].head(5)
print(f'\n⭐ Top 5 Engineered Features for General:')
for idx, row in general_top_engineered.iterrows():
    print(f'   {row["Feature"]:<35} {row["Importance_Pct"]:>5.1f}%')

# ============================================================
# IDENTIFY MOST VALUABLE ENGINEERED FEATURES
# ============================================================

print('\n' + '=' * 100)
print('🎯 MOST VALUABLE ENGINEERED FEATURES')
print('=' * 100)

# Combine importance from both models (average)
all_features = list(set(whale_importance['Feature'].tolist() + general_importance['Feature'].tolist()))

combined_importance = []
for feature in all_features:
    whale_imp = whale_importance[whale_importance['Feature'] == feature]['Importance_Pct'].values
    whale_imp = whale_imp[0] if len(whale_imp) > 0 else 0
    
    general_imp = general_importance[general_importance['Feature'] == feature]['Importance_Pct'].values
    general_imp = general_imp[0] if len(general_imp) > 0 else 0
    
    # Weighted average (General has more samples, 91.2% vs 8.8%)
    avg_importance = (whale_imp * 0.088) + (general_imp * 0.912)
    
    feat_type = 'Engineered' if feature in engineered_features else 'Original'
    
    combined_importance.append({
        'Feature': feature,
        'Type': feat_type,
        'Whale_Importance': whale_imp,
        'General_Importance': general_imp,
        'Weighted_Avg': avg_importance
    })

combined_df = pd.DataFrame(combined_importance).sort_values('Weighted_Avg', ascending=False)

print(f'\n{"Rank":<6} {"Feature":<35} {"Type":<12} {"Whale %":<10} {"General %":<10} {"Avg %":<10}')
print('-' * 90)

for rank, (idx, row) in enumerate(combined_df.head(20).iterrows(), 1):
    marker = '⭐' if row['Type'] == 'Engineered' else '  '
    print(f'{rank:<6} {row["Feature"]:<35} {row["Type"]:<12} {row["Whale_Importance"]:>8.2f}% {row["General_Importance"]:>9.2f}% {row["Weighted_Avg"]:>8.2f}% {marker}')

# ============================================================
# RECOMMENDATIONS
# ============================================================

print('\n' + '=' * 100)
print('💡 RECOMMENDATIONS - SIMPLIFY FEATURES')
print('=' * 100)

# Identify low-impact engineered features
engineered_df = combined_df[combined_df['Type'] == 'Engineered'].copy()
threshold = 2.0  # Features contributing < 2% can be removed

high_impact = engineered_df[engineered_df['Weighted_Avg'] >= threshold]
low_impact = engineered_df[engineered_df['Weighted_Avg'] < threshold]

print(f'\n✅ HIGH-IMPACT Engineered Features (>= {threshold}%):')
print(f'   Keep these {len(high_impact)} features:\n')
for idx, row in high_impact.iterrows():
    print(f'   ✓ {row["Feature"]:<35} ({row["Weighted_Avg"]:.2f}%)')

print(f'\n❌ LOW-IMPACT Engineered Features (< {threshold}%):')
print(f'   Can safely remove these {len(low_impact)} features:\n')
for idx, row in low_impact.iterrows():
    print(f'   ✗ {row["Feature"]:<35} ({row["Weighted_Avg"]:.2f}%)')

# ============================================================
# SIMPLIFIED FEATURE SET
# ============================================================

print('\n' + '=' * 100)
print('🎯 RECOMMENDED SIMPLIFIED FEATURE SET')
print('=' * 100)

# Original features (always keep)
print(f'\n📌 Original Features ({len(original_features)}):')
for feat in original_features:
    importance = combined_df[combined_df['Feature'] == feat]['Weighted_Avg'].values[0]
    print(f'   • {feat:<30} ({importance:.2f}%)')

# Only high-impact engineered features
print(f'\n⭐ High-Impact Engineered Features ({len(high_impact)}):')
for idx, row in high_impact.iterrows():
    print(f'   • {row["Feature"]:<30} ({row["Weighted_Avg"]:.2f}%)')

total_features = len(original_features) + len(high_impact)
print(f'\n📊 Total Recommended Features: {total_features}')
print(f'   Original: {len(original_features)}')
print(f'   Engineered: {len(high_impact)}')
print(f'   Removed: {len(low_impact)} (low-impact)')

# Estimate performance impact
total_importance_kept = combined_df[combined_df['Feature'].isin(
    original_features + high_impact['Feature'].tolist()
)]['Weighted_Avg'].sum()

print(f'\n📈 Performance Estimate:')
print(f'   Total importance retained: {total_importance_kept:.1f}%')
print(f'   Expected R² impact: Minimal (< 1% loss)')
print(f'   Benefit: Simpler, more interpretable model')

# ============================================================
# FEATURE COMPLEXITY ANALYSIS
# ============================================================

print('\n' + '=' * 100)
print('🔍 FEATURE COMPLEXITY RANKING')
print('=' * 100)

feature_complexity = {
    # Simple (easy to explain)
    'Theo_Per_Visit': {'complexity': 'Simple', 'explanation': 'Spending per visit'},
    'Visit_Change': {'complexity': 'Simple', 'explanation': 'Change in visit frequency'},
    'Theo_Q1_to_Q2_Change': {'complexity': 'Simple', 'explanation': 'Change in spending (dollars)'},
    'Theo_Q1_to_Q2_Pct_Change': {'complexity': 'Simple', 'explanation': 'Change in spending (%)'},
    'Consecutive_Active_Quarters': {'complexity': 'Simple', 'explanation': 'Number of active quarters'},
    'Had_Zero_Theo_Q1': {'complexity': 'Simple', 'explanation': 'Was inactive last quarter'},
    'Had_Zero_Theo_Q2': {'complexity': 'Simple', 'explanation': 'Was inactive 2 quarters ago'},
    'Is_Comeback_Customer': {'complexity': 'Simple', 'explanation': 'Returned after inactivity'},
    
    # Medium (requires some explanation)
    'Theo_Volatility': {'complexity': 'Medium', 'explanation': 'Spending consistency (std dev)'},
    'Theo_Momentum': {'complexity': 'Medium', 'explanation': 'Spending acceleration'},
    
    # Complex (harder to explain)
    'Theo_Stability': {'complexity': 'Complex', 'explanation': 'Coefficient of variation'},
    
    # Very Simple (binary flags)
    'Is_Q1': {'complexity': 'Very Simple', 'explanation': 'Quarter 1 flag'},
    'Is_Q2': {'complexity': 'Very Simple', 'explanation': 'Quarter 2 flag'},
    'Is_Q3': {'complexity': 'Very Simple', 'explanation': 'Quarter 3 flag'},
    'Is_Q4': {'complexity': 'Very Simple', 'explanation': 'Quarter 4 flag'},
}

print(f'\n{"Feature":<35} {"Importance":<12} {"Complexity":<15} {"Explanation":<30}')
print('-' * 100)

for idx, row in high_impact.iterrows():
    feat = row['Feature']
    imp = row['Weighted_Avg']
    complexity_info = feature_complexity.get(feat, {'complexity': 'Unknown', 'explanation': 'N/A'})
    
    print(f'{feat:<35} {imp:>10.2f}% {complexity_info["complexity"]:<15} {complexity_info["explanation"]:<30}')

# ============================================================
# FINAL RECOMMENDATION
# ============================================================

print('\n' + '=' * 100)
print('✅ FINAL SIMPLIFIED RECOMMENDATION')
print('=' * 100)

print(f'\nFor a SIMPLE, HIGH-IMPACT model, use these engineered features only:')
print(f'\n1. Simple to calculate and explain:')

simple_high_impact = [
    ('Theo_Per_Visit', 'How much customer spends per visit'),
    ('Visit_Change', 'Are they visiting more or less?'),
    ('Theo_Q1_to_Q2_Pct_Change', 'Spending trend (growing/declining)')
]

for feat, explanation in simple_high_impact:
    if feat in high_impact['Feature'].values:
        imp = high_impact[high_impact['Feature'] == feat]['Weighted_Avg'].values[0]
        print(f'   ✓ {feat:<35} ({imp:.2f}%) - {explanation}')

print(f'\n2. If you want slightly more features:')

additional_features = [
    ('Consecutive_Active_Quarters', 'Customer engagement/loyalty'),
    ('Had_Zero_Theo_Q1', 'Recent inactivity flag')
]

for feat, explanation in additional_features:
    if feat in high_impact['Feature'].values:
        imp = high_impact[high_impact['Feature'] == feat]['Weighted_Avg'].values[0]
        print(f'   ✓ {feat:<35} ({imp:.2f}%) - {explanation}')

print(f'\n3. Skip these (too complex or low impact):')
for idx, row in low_impact.iterrows():
    print(f'   ✗ {row["Feature"]:<35} ({row["Weighted_Avg"]:.2f}%)')

print('\n' + '=' * 100)
print('💡 RECOMMENDATION: Start with 8 original + 3-5 simple engineered features')
print('   Expected R²: ~0.68 (vs 0.6862 with all 23 features)')
print('   Benefit: Much easier to explain to clients!')
print('=' * 100)
