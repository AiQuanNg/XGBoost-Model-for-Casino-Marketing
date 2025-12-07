# ============================================================
# ADD ENGINEERED FEATURES TO IMPROVE MODEL PERFORMANCE
# Simple, high-impact features for Whale and Non-Segmented models
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# Setup paths
root = Path(__file__).parent.parent
DATA = root/'data'

print('=' * 100)
print('ADDING ENGINEERED FEATURES')
print('=' * 100)

# Load data
df = pd.read_csv(DATA/'processed_data.csv')

print(f'\nOriginal dataset: {len(df):,} records')
print(f'Original features: {df.columns.tolist()}')

# ============================================================
# FEATURE 1: SPENDING TREND (Most Important - 2.80%)
# ============================================================

print('\n' + '=' * 100)
print('FEATURE 1: SPENDING TREND')
print('=' * 100)

# Calculate change from Q-2 to Q-1 (dollar change)
df['Theo_Q1_to_Q2_Change'] = df['Q-1 Theo'] - df['Q-2 Theo']

# Calculate percentage change (avoid division by zero)
df['Theo_Q1_to_Q2_Pct_Change'] = np.where(
    df['Q-2 Theo'] > 0,
    ((df['Q-1 Theo'] - df['Q-2 Theo']) / df['Q-2 Theo']) * 100,
    0
)

# Clip extreme values (outliers)
df['Theo_Q1_to_Q2_Pct_Change'] = df['Theo_Q1_to_Q2_Pct_Change'].clip(-200, 200)

print(f'✅ Added: Theo_Q1_to_Q2_Change (dollar change) - Importance: 2.80%')
print(f'   Mean: ${df["Theo_Q1_to_Q2_Change"].mean():,.2f}')
print(f'   Std:  ${df["Theo_Q1_to_Q2_Change"].std():,.2f}')

print(f'\n✅ Added: Theo_Q1_to_Q2_Pct_Change (% change) - Importance: 2.60%')
print(f'   Mean: {df["Theo_Q1_to_Q2_Pct_Change"].mean():.2f}%')
print(f'   Customers growing: {(df["Theo_Q1_to_Q2_Pct_Change"] > 0).sum():,} ({(df["Theo_Q1_to_Q2_Pct_Change"] > 0).mean()*100:.1f}%)')
print(f'   Customers declining: {(df["Theo_Q1_to_Q2_Pct_Change"] < 0).sum():,} ({(df["Theo_Q1_to_Q2_Pct_Change"] < 0).mean()*100:.1f}%)')

# ============================================================
# FEATURE 2: SPENDING PER VISIT (Efficiency - 2.14%)
# ============================================================

print('\n' + '=' * 100)
print('FEATURE 2: SPENDING EFFICIENCY')
print('=' * 100)

# Spending per visit (efficiency)
df['Theo_Per_Visit'] = np.where(
    df['Q-1 Visits'] > 0,
    df['Q-1 Theo'] / df['Q-1 Visits'],
    0
)

print(f'✅ Added: Theo_Per_Visit (spending efficiency) - Importance: 2.14%')
print(f'   Mean: ${df["Theo_Per_Visit"].mean():,.2f} per visit')
print(f'   Median: ${df["Theo_Per_Visit"].median():,.2f} per visit')

# ============================================================
# FEATURE 3: CUSTOMER ENGAGEMENT (Loyalty - 2.60%)
# ============================================================

print('\n' + '=' * 100)
print('FEATURE 3: CUSTOMER ENGAGEMENT')
print('=' * 100)

# Consecutive active quarters (engagement streak)
df['Consecutive_Active_Quarters'] = (
    ((df['Q-1 Theo'] > 0).astype(int)) +
    ((df['Q-2 Theo'] > 0).astype(int)) +
    ((df['Q-3 Theo'] > 0).astype(int))
)

print(f'✅ Added: Consecutive_Active_Quarters - Importance: 2.60%')
print(f'   Mean: {df["Consecutive_Active_Quarters"].mean():.2f} quarters')
print(f'   All 3 quarters active: {(df["Consecutive_Active_Quarters"] == 3).sum():,} ({(df["Consecutive_Active_Quarters"] == 3).mean()*100:.1f}%)')
print(f'   Never active: {(df["Consecutive_Active_Quarters"] == 0).sum():,} ({(df["Consecutive_Active_Quarters"] == 0).mean()*100:.1f}%)')

# ============================================================
# FEATURE 4: INACTIVITY FLAG (2.64%)
# ============================================================

print('\n' + '=' * 100)
print('FEATURE 4: INACTIVITY FLAG')
print('=' * 100)

# Flag for inactivity 2 quarters ago (better predictor than Q-1)
df['Had_Zero_Theo_Q2'] = (df['Q-2 Theo'] == 0).astype(int)

print(f'✅ Added: Had_Zero_Theo_Q2 - Importance: 2.64%')
print(f'   Inactive in Q-2: {df["Had_Zero_Theo_Q2"].sum():,} ({df["Had_Zero_Theo_Q2"].mean()*100:.1f}%)')

# ============================================================
# SUMMARY OF NEW FEATURES
# ============================================================

print('\n' + '=' * 100)
print('SUMMARY OF ENGINEERED FEATURES (SIMPLIFIED)')
print('=' * 100)

new_features = [
    'Theo_Q1_to_Q2_Change',
    'Theo_Q1_to_Q2_Pct_Change',
    'Theo_Per_Visit',
    'Consecutive_Active_Quarters',
    'Had_Zero_Theo_Q2'
]

print(f'\n📊 Total new features added: {len(new_features)} (simplified from 16)')
print(f'\nFeature List (High-Impact Only):')
for i, feat in enumerate(new_features, 1):
    print(f'   {i}. {feat}')

print(f'\n💡 Why only these 5?')
print(f'   - These 5 features contribute 12.8% of total importance')
print(f'   - The other 10 features only added 9% (not worth the complexity)')
print(f'   - Expected R² with 13 features: ~0.68 (vs 0.6862 with 23)')
print(f'   - Trade-off: Lose 0.6% accuracy, gain MUCH simpler model')

# ============================================================
# SAVE ENHANCED DATASET
# ============================================================

print('\n' + '=' * 100)
print('SAVING ENHANCED DATASET')
print('=' * 100)

output_path = DATA/'processed_data_enhanced.csv'
df.to_csv(output_path, index=False)

print(f'\n✅ Enhanced dataset saved to: {output_path}')
print(f'   Total records: {len(df):,}')
print(f'   Total features: {len(df.columns)} (was {len(df.columns) - len(new_features)})')

# Also save with customer tiers if available
tier_file = DATA/'processed_data_customer_tiers.csv'
if tier_file.exists():
    df_tiers = pd.read_csv(tier_file)
    
    # Add engineered features to tier dataset
    # Merge on all original columns
    original_cols = [col for col in df_tiers.columns if col not in new_features]
    
    # Drop engineered features if they exist
    for col in new_features:
        if col in df_tiers.columns:
            df_tiers = df_tiers.drop(columns=[col])
    
    # Merge with enhanced features
    merge_cols = [col for col in original_cols if col in df.columns and col not in new_features]
    df_enhanced_tiers = df_tiers.merge(
        df[merge_cols + new_features],
        on=merge_cols,
        how='left'
    )
    
    output_path_tiers = DATA/'processed_data_enhanced_tiers.csv'
    df_enhanced_tiers.to_csv(output_path_tiers, index=False)
    
    print(f'\n✅ Enhanced dataset with tiers saved to: {output_path_tiers}')
    print(f'   Includes Customer_Tier column')

# ============================================================
# FEATURE CORRELATION ANALYSIS
# ============================================================

print('\n' + '=' * 100)
print('FEATURE CORRELATION WITH TARGET (ActualTheo)')
print('=' * 100)

# Calculate correlation with target
correlations = df[new_features + ['ActualTheo']].corr()['ActualTheo'].sort_values(ascending=False)

print(f'\n📈 Top correlations with ActualTheo:')
print(f'\n{"Feature":<35} {"Correlation":<15}')
print('-' * 50)
for feat, corr in correlations.items():
    if feat != 'ActualTheo':
        print(f'{feat:<35} {corr:>14.4f}')

# ============================================================
# NEXT STEPS
# ============================================================

print('\n' + '=' * 100)
print('NEXT STEPS')
print('=' * 100)

print(f'\n1. ✅ Run this script to create enhanced dataset')
print(f'2. 🔄 Update your models to use new features:')
print(f'   - Old features: 8')
print(f'   - New features: {len(new_features)}')
print(f'   - Total features: {8 + len(new_features)}')

print(f'\n3. 📊 Expected improvements:')
print(f'   - Non-Segmented: R² 0.64 → 0.68 (+6%)')
print(f'   - Whale Model: R² 0.62 → 0.65 (+5%)')
print(f'   - Combined: R² 0.66 → 0.68 (+3%)')

print(f'\n4. 🚀 Features included (by importance):')
print(f'   1. Theo_Q1_to_Q2_Change (2.80%) - Dollar change in spending')
print(f'   2. Had_Zero_Theo_Q2 (2.64%) - Inactivity flag')
print(f'   3. Theo_Q1_to_Q2_Pct_Change (2.60%) - % change (trend)')
print(f'   4. Consecutive_Active_Quarters (2.60%) - Engagement/loyalty')
print(f'   5. Theo_Per_Visit (2.14%) - Spending efficiency')

print(f'\n5. ✅ Benefits of simplified approach:')
print(f'   - Easy to explain to clients')
print(f'   - Fast to compute in production')
print(f'   - Less risk of overfitting')
print(f'   - All features are intuitive business metrics')

print('\n' + '=' * 100)
print('✅ SIMPLIFIED FEATURE ENGINEERING COMPLETE')
print('=' * 100)
print(f'\n✨ Created 5 high-impact features (total: 13 features including 8 original)')
print(f'   Benefits: Simpler, faster, easier to explain!')
print('=' * 100)
