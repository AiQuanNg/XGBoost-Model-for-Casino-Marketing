import pandas as pd
import numpy as np
from pathlib import Path

# Setup paths
project_root = Path(__file__).parent.parent
data_dir = project_root / 'data'

print("=" * 80)
print("FEATURE ENGINEERING - WEEK 2")
print("=" * 80)

# Load processed data
print("\n📊 Loading processed data...")
df = pd.read_csv(data_dir / 'processed_data.csv')
print(f"✅ Loaded {len(df):,} rows")

# Display original features
original_features = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo', 
                    'Q-1 Visits', 'Q-2 Visits',
                    'Age', 'Distance_From_Prop', 'PD_Program']

print(f"\n📋 Original 8 Features:")
for i, feat in enumerate(original_features, 1):
    print(f"   {i}. {feat}")

# ============================================================
# STRATEGY 1: KEEP ORIGINAL 8 + ADD ENGINEERED FEATURES
# ============================================================
print("\n" + "=" * 80)
print("STRATEGY 1: Original 8 + Engineered Features (13 total)")
print("=" * 80)

df_strategy1 = df.copy()

# 1. Momentum Features (Growth/Decline)
print("\n🔧 Creating momentum features...")
df_strategy1['Theo_Trend'] = df_strategy1['Q-1 Theo'] / (df_strategy1['Q-2 Theo'] + 1)
df_strategy1['Theo_Momentum'] = (df_strategy1['Q-1 Theo'] - df_strategy1['Q-2 Theo']) / (df_strategy1['Q-2 Theo'] + 1)
df_strategy1['Visit_Trend'] = df_strategy1['Q-1 Visits'] / (df_strategy1['Q-2 Visits'] + 1)

# 2. Value Density Features (Spend per visit)
print("🔧 Creating value density features...")
df_strategy1['Spend_Per_Visit_Q1'] = df_strategy1['Q-1 Theo'] / (df_strategy1['Q-1 Visits'] + 1)
df_strategy1['Spend_Per_Visit_Q2'] = df_strategy1['Q-2 Theo'] / (df_strategy1['Q-2 Visits'] + 1)

# 3. Volatility Features (Stability)
print("🔧 Creating volatility features...")
df_strategy1['Theo_Volatility'] = df_strategy1[['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo']].std(axis=1)
df_strategy1['Visit_Consistency'] = df_strategy1[['Q-1 Visits', 'Q-2 Visits']].std(axis=1)

# 4. Interaction Features
print("🔧 Creating interaction features...")
df_strategy1['Distance_Age_Interaction'] = df_strategy1['Distance_From_Prop'] * df_strategy1['Age']

# Replace inf/nan values
df_strategy1 = df_strategy1.replace([np.inf, -np.inf], 0)
df_strategy1 = df_strategy1.fillna(0)

strategy1_features = original_features + [
    'Theo_Trend', 'Theo_Momentum', 'Visit_Trend',
    'Spend_Per_Visit_Q1', 'Spend_Per_Visit_Q2',
    'Theo_Volatility', 'Visit_Consistency',
    'Distance_Age_Interaction'
]

print(f"\n✅ Strategy 1 Features ({len(strategy1_features)} total):")
for i, feat in enumerate(strategy1_features, 1):
    marker = "⭐ NEW" if feat not in original_features else ""
    print(f"   {i:2d}. {feat:<30} {marker}")

# ============================================================
# STRATEGY 2: REPLACE WEAK FEATURES (KEEP 8 TOTAL)
# ============================================================
print("\n" + "=" * 80)
print("STRATEGY 2: Replace Weak Features (Keep 8 total)")
print("=" * 80)

df_strategy2 = df.copy()

# Remove weak features: Age (4.16%), PD_Program (0.75%)
# Add strongest engineered features

# Calculate all engineered features
df_strategy2['Theo_Trend'] = df_strategy2['Q-1 Theo'] / (df_strategy2['Q-2 Theo'] + 1)
df_strategy2['Spend_Per_Visit_Q1'] = df_strategy2['Q-1 Theo'] / (df_strategy2['Q-1 Visits'] + 1)
df_strategy2['Theo_Volatility'] = df_strategy2[['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo']].std(axis=1)
df_strategy2['Visit_Trend'] = df_strategy2['Q-1 Visits'] / (df_strategy2['Q-2 Visits'] + 1)
df_strategy2['Theo_Momentum'] = (df_strategy2['Q-1 Theo'] - df_strategy2['Q-2 Theo']) / (df_strategy2['Q-2 Theo'] + 1)

# Replace inf/nan
df_strategy2 = df_strategy2.replace([np.inf, -np.inf], 0)
df_strategy2 = df_strategy2.fillna(0)

strategy2_features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Distance_From_Prop',
    'Theo_Trend',           # Replace Age
    'Spend_Per_Visit_Q1'    # Replace PD_Program
]

print(f"\n✅ Strategy 2 Features ({len(strategy2_features)} total):")
for i, feat in enumerate(strategy2_features, 1):
    if feat in ['Theo_Trend', 'Spend_Per_Visit_Q1']:
        print(f"   {i}. {feat:<30} ⭐ NEW (replaced weak feature)")
    else:
        print(f"   {i}. {feat:<30}")

# ============================================================
# STRATEGY 3: BEST OF BOTH (10 FEATURES)
# ============================================================
print("\n" + "=" * 80)
print("STRATEGY 3: Best Features (10 total)")
print("=" * 80)

df_strategy3 = df.copy()

# Calculate engineered features
df_strategy3['Theo_Trend'] = df_strategy3['Q-1 Theo'] / (df_strategy3['Q-2 Theo'] + 1)
df_strategy3['Spend_Per_Visit_Q1'] = df_strategy3['Q-1 Theo'] / (df_strategy3['Q-1 Visits'] + 1)
df_strategy3['Visit_Trend'] = df_strategy3['Q-1 Visits'] / (df_strategy3['Q-2 Visits'] + 1)
df_strategy3['Theo_Volatility'] = df_strategy3[['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo']].std(axis=1)

# Replace inf/nan
df_strategy3 = df_strategy3.replace([np.inf, -np.inf], 0)
df_strategy3 = df_strategy3.fillna(0)

strategy3_features = [
    'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
    'Q-1 Visits', 'Q-2 Visits',
    'Distance_From_Prop',
    'Theo_Trend',           # Growth momentum
    'Spend_Per_Visit_Q1',   # Value per visit
    'Visit_Trend',          # Engagement momentum
    'Theo_Volatility'       # Stability indicator
]

print(f"\n✅ Strategy 3 Features ({len(strategy3_features)} total):")
for i, feat in enumerate(strategy3_features, 1):
    if feat not in original_features:
        print(f"   {i:2d}. {feat:<30} ⭐ NEW")
    else:
        print(f"   {i:2d}. {feat:<30}")

# ============================================================
# SAVE ALL STRATEGIES
# ============================================================
print("\n" + "=" * 80)
print("SAVING ENGINEERED DATASETS")
print("=" * 80)

# Prepare for train/test split
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
for df_temp in [df_strategy1, df_strategy2, df_strategy3]:
    df_temp['quarter_num'] = df_temp['QuarterName'].map(quarter_mapping)
    df_temp['time_index'] = df_temp['YearID'] * 4 + df_temp['quarter_num']

# Strategy 1: Original 8 + Engineered (13 features)
train_df1 = df_strategy1[df_strategy1['time_index'] <= 5].copy()
val_df1 = df_strategy1[df_strategy1['time_index'] == 6].copy()
test_df1 = df_strategy1[df_strategy1['time_index'] > 6].copy()

X_train_s1 = train_df1[strategy1_features]
y_train_s1 = train_df1['ActualTheo']
X_val_s1 = val_df1[strategy1_features]
y_val_s1 = val_df1['ActualTheo']
X_test_s1 = test_df1[strategy1_features]
y_test_s1 = test_df1['ActualTheo']

X_train_s1.to_csv(data_dir / 'X_train_strategy1.csv', index=False)
y_train_s1.to_csv(data_dir / 'y_train_strategy1.csv', index=False)
X_test_s1.to_csv(data_dir / 'X_test_strategy1.csv', index=False)
y_test_s1.to_csv(data_dir / 'y_test_strategy1.csv', index=False)
print(f"✅ Strategy 1 saved: {len(X_train_s1):,} train, {len(X_test_s1):,} test")

# Strategy 2: Replace weak features (8 features)
train_df2 = df_strategy2[df_strategy2['time_index'] <= 5].copy()
val_df2 = df_strategy2[df_strategy2['time_index'] == 6].copy()
test_df2 = df_strategy2[df_strategy2['time_index'] > 6].copy()

X_train_s2 = train_df2[strategy2_features]
y_train_s2 = train_df2['ActualTheo']
X_val_s2 = val_df2[strategy2_features]
y_val_s2 = val_df2['ActualTheo']
X_test_s2 = test_df2[strategy2_features]
y_test_s2 = test_df2['ActualTheo']

X_train_s2.to_csv(data_dir / 'X_train_strategy2.csv', index=False)
y_train_s2.to_csv(data_dir / 'y_train_strategy2.csv', index=False)
X_test_s2.to_csv(data_dir / 'X_test_strategy2.csv', index=False)
y_test_s2.to_csv(data_dir / 'y_test_strategy2.csv', index=False)
print(f"✅ Strategy 2 saved: {len(X_train_s2):,} train, {len(X_test_s2):,} test")

# Strategy 3: Best features (10 features)
train_df3 = df_strategy3[df_strategy3['time_index'] <= 5].copy()
val_df3 = df_strategy3[df_strategy3['time_index'] == 6].copy()
test_df3 = df_strategy3[df_strategy3['time_index'] > 6].copy()

X_train_s3 = train_df3[strategy3_features]
y_train_s3 = train_df3['ActualTheo']
X_val_s3 = val_df3[strategy3_features]
y_val_s3 = val_df3['ActualTheo']
X_test_s3 = test_df3[strategy3_features]
y_test_s3 = test_df3['ActualTheo']

X_train_s3.to_csv(data_dir / 'X_train_strategy3.csv', index=False)
y_train_s3.to_csv(data_dir / 'y_train_strategy3.csv', index=False)
X_test_s3.to_csv(data_dir / 'X_test_strategy3.csv', index=False)
y_test_s3.to_csv(data_dir / 'y_test_strategy3.csv', index=False)
print(f"✅ Strategy 3 saved: {len(X_train_s3):,} train, {len(X_test_s3):,} test")

# ============================================================
# FEATURE DESCRIPTIONS
# ============================================================
print("\n" + "=" * 80)
print("FEATURE DESCRIPTIONS")
print("=" * 80)

feature_descriptions = {
    'Theo_Trend': 'Q-1 Theo / Q-2 Theo - Growth rate (>1 = growing, <1 = declining)',
    'Theo_Momentum': '(Q-1 - Q-2) / Q-2 - Acceleration rate',
    'Visit_Trend': 'Q-1 Visits / Q-2 Visits - Visit frequency change',
    'Spend_Per_Visit_Q1': 'Q-1 Theo / Q-1 Visits - Recent value per visit',
    'Spend_Per_Visit_Q2': 'Q-2 Theo / Q-2 Visits - Historical value per visit',
    'Theo_Volatility': 'std(Q-1, Q-2, Q-3 Theo) - Spending consistency',
    'Visit_Consistency': 'std(Q-1, Q-2 Visits) - Visit stability',
    'Distance_Age_Interaction': 'Distance × Age - Combined demographic effect'
}

print("\n🔍 New Feature Explanations:")
for feat, desc in feature_descriptions.items():
    print(f"\n   {feat}:")
    print(f"   └─ {desc}")

print("\n" + "=" * 80)
print("✅ FEATURE ENGINEERING COMPLETE!")
print("=" * 80)

print(f"\n📁 Created datasets:")
print(f"   - Strategy 1 (13 features): X_train_strategy1.csv, X_test_strategy1.csv")
print(f"   - Strategy 2 (8 features):  X_train_strategy2.csv, X_test_strategy2.csv")
print(f"   - Strategy 3 (10 features): X_train_strategy3.csv, X_test_strategy3.csv")

print(f"\n🎯 Next Step:")
print(f"   Run: python scripts/compare_strategies.py")
print(f"   To test which strategy performs best")
