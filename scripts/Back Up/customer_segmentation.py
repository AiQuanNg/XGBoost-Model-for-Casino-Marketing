import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Setup paths
project_root = Path(__file__).parent.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results'
models_dir = project_root / 'models'

print("=" * 80)
print("CUSTOMER SEGMENTATION - BUILD SPECIALIZED MODELS")
print("=" * 80)

# ============================================================
# SECTION 1: UNDERSTAND SEGMENTATION STRATEGY
# ============================================================
print("\n" + "=" * 80)
print("SEGMENTATION STRATEGY EXPLANATION")
print("=" * 80)

print("""
📚 WHAT IS CUSTOMER SEGMENTATION?
   Instead of one model predicting for ALL customers, we:
   1. Group customers with similar characteristics
   2. Build separate specialized models for each group
   3. Use the appropriate model for each customer type

🎯 WHY DOES IT WORK?
   - High spenders ($10k+): Behavior driven by big wins/losses, VIP treatment
   - Medium spenders ($1k-$10k): Regular players, consistent patterns
   - Low/Zero spenders (<$1k): Sporadic, hard to predict, may have churned
   
   These groups have DIFFERENT patterns → need DIFFERENT models!

🔍 SEGMENTATION METHOD USED:
   RFM-Based Segmentation (Recency, Frequency, Monetary)
   - Monetary: Total spending (Q-1 + Q-2 + Q-3 Theo)
   - Frequency: Total visits (Q-1 + Q-2 Visits)
   - Recency: Most recent activity (Q-1 Theo, Q-1 Visits)
   
   We'll use MONETARY as primary segmentation (spending level)
""")

# ============================================================
# SECTION 2: LOAD DATA AND ANALYZE DISTRIBUTION
# ============================================================
print("\n" + "=" * 80)
print("STEP 1: LOAD DATA & ANALYZE DISTRIBUTION")
print("=" * 80)

# Load best strategy data (Strategy 1 with 16 features)
print("\n📊 Loading Strategy 1 data (best performing)...")
df_full = pd.read_csv(data_dir / 'processed_data.csv')

# Recreate engineered features
print("🔧 Recreating engineered features...")
df_full['Theo_Trend'] = df_full['Q-1 Theo'] / (df_full['Q-2 Theo'] + 1)
df_full['Theo_Momentum'] = (df_full['Q-1 Theo'] - df_full['Q-2 Theo']) / (df_full['Q-2 Theo'] + 1)
df_full['Visit_Trend'] = df_full['Q-1 Visits'] / (df_full['Q-2 Visits'] + 1)
df_full['Spend_Per_Visit_Q1'] = df_full['Q-1 Theo'] / (df_full['Q-1 Visits'] + 1)
df_full['Spend_Per_Visit_Q2'] = df_full['Q-2 Theo'] / (df_full['Q-2 Visits'] + 1)
df_full['Theo_Volatility'] = df_full[['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo']].std(axis=1)
df_full['Visit_Consistency'] = df_full[['Q-1 Visits', 'Q-2 Visits']].std(axis=1)
df_full['Distance_Age_Interaction'] = df_full['Distance_From_Prop'] * df_full['Age']

# Replace inf/nan
df_full = df_full.replace([np.inf, -np.inf], 0)
df_full = df_full.fillna(0)

# Create time index for train/test split
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
df_full['quarter_num'] = df_full['QuarterName'].map(quarter_mapping)
df_full['time_index'] = df_full['YearID'] * 4 + df_full['quarter_num']

# Split into train/test (time-based)
train_df = df_full[df_full['time_index'] <= 6].copy()  # Q1-Q6 for training
test_df = df_full[df_full['time_index'] > 6].copy()    # Q7-Q8 for testing

print(f"✅ Data loaded: {len(train_df):,} train, {len(test_df):,} test")

# ============================================================
# SECTION 3: ANALYZE CUSTOMER DISTRIBUTION
# ============================================================
print("\n" + "=" * 80)
print("STEP 2: ANALYZE CUSTOMER SPENDING DISTRIBUTION")
print("=" * 80)

print("""
🔍 METHOD: We'll analyze the TARGET variable (ActualTheo) distribution
   to find natural breakpoints for segmentation.
""")

# Analyze target distribution
print("\n📊 Overall Spending Distribution (ActualTheo):")
print(df_full['ActualTheo'].describe())

# Calculate percentiles
percentiles = [10, 25, 50, 75, 90, 95, 99]
print(f"\n📈 Spending Percentiles:")
for p in percentiles:
    val = df_full['ActualTheo'].quantile(p/100)
    print(f"   {p:2d}th percentile: ${val:>10,.2f}")

# Count zero/low spenders
zero_count = (df_full['ActualTheo'] == 0).sum()
low_count = (df_full['ActualTheo'] < 100).sum()
print(f"\n⚠️ Special Cases:")
print(f"   Zero spenders: {zero_count:>8,} ({zero_count/len(df_full)*100:.1f}%)")
print(f"   Low (<$100):   {low_count:>8,} ({low_count/len(df_full)*100:.1f}%)")

# ============================================================
# SECTION 4: DEFINE SEGMENTATION STRATEGY
# ============================================================
print("\n" + "=" * 80)
print("STEP 3: DEFINE CUSTOMER SEGMENTS")
print("=" * 80)

print("""
🎯 SEGMENTATION STRATEGY:
   Based on the distribution, we'll create 4 segments:
   
   1. ZERO/INACTIVE ($0)
      - No spending in prediction period
      - May have churned or on break
      - Strategy: Simple model or rule-based (predict $0 or small amount)
   
   2. LOW SPENDERS ($0.01 - $1,000)
      - Occasional visitors
      - Small bets, recreational players
      - Strategy: Focus on visit frequency and consistency
   
   3. MEDIUM SPENDERS ($1,000 - $10,000)
      - Regular players, core customer base
      - Predictable patterns
      - Strategy: Standard XGBoost with all features
   
   4. HIGH SPENDERS ($10,000+)
      - VIP customers, high rollers
      - Large bets, potentially volatile
      - Strategy: Focus on trends and volatility features

📊 WHY THESE THRESHOLDS?
   - $0: Natural boundary (inactive customers)
   - $1,000: Separates casual from committed players
   - $10,000: Identifies VIP tier (top ~10-25% spenders)
""")

# Define segmentation thresholds
SEGMENT_THRESHOLDS = {
    'zero': 0,
    'low': 1000,
    'medium': 10000,
    'high': float('inf')
}

# Create segment labels based on HISTORICAL spending (Q-1 + Q-2 + Q-3)
# WHY? We segment based on what we KNOW (past), not what we PREDICT (future)
print("\n🔧 Creating customer segments based on historical spending...")

def assign_segment(row):
    """
    Assign customer to segment based on RECENT spending (Q-1 Theo)
    
    WHY Q-1 Theo?
    - Most recent behavior is best predictor of current tier
    - Customers move between segments over time
    - Q-1 Theo has 48% feature importance in our model
    """
    recent_spend = row['Q-1 Theo']
    
    if recent_spend == 0:
        return 'zero'
    elif recent_spend <= SEGMENT_THRESHOLDS['low']:
        return 'low'
    elif recent_spend <= SEGMENT_THRESHOLDS['medium']:
        return 'medium'
    else:
        return 'high'

train_df['segment'] = train_df.apply(assign_segment, axis=1)
test_df['segment'] = test_df.apply(assign_segment, axis=1)

# Display segment distribution
print("\n📊 Segment Distribution:")
print("\nTraining Set:")
train_segment_dist = train_df['segment'].value_counts().sort_index()
for seg, count in train_segment_dist.items():
    pct = count / len(train_df) * 100
    avg_spend = train_df[train_df['segment'] == seg]['ActualTheo'].mean()
    print(f"   {seg.upper():8} : {count:>8,} ({pct:>5.1f}%) | Avg Target: ${avg_spend:>10,.2f}")

print("\nTest Set:")
test_segment_dist = test_df['segment'].value_counts().sort_index()
for seg, count in test_segment_dist.items():
    pct = count / len(test_df) * 100
    avg_spend = test_df[test_df['segment'] == seg]['ActualTheo'].mean()
    print(f"   {seg.upper():8} : {count:>8,} ({pct:>5.1f}%) | Avg Target: ${avg_spend:>10,.2f}")

# ============================================================
# SECTION 5: PREPARE FEATURES FOR EACH SEGMENT
# ============================================================
print("\n" + "=" * 80)
print("STEP 4: PREPARE FEATURES FOR EACH SEGMENT")
print("=" * 80)

print("""
🎯 FEATURE SELECTION STRATEGY:
   Different segments need different features!
   
   - ZERO/LOW: Focus on engagement (visits, recency)
   - MEDIUM: Use all features (balanced)
   - HIGH: Emphasize trends, volatility, and momentum
""")

# Define feature sets for each segment
feature_sets = {
    'zero': [
        'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
        'Q-1 Visits', 'Q-2 Visits',
        'Distance_From_Prop', 'Age',
        'Visit_Trend', 'Theo_Trend'
    ],
    'low': [
        'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
        'Q-1 Visits', 'Q-2 Visits',
        'Distance_From_Prop', 'Age',
        'Visit_Trend', 'Theo_Trend', 'Spend_Per_Visit_Q1'
    ],
    'medium': [
        'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
        'Q-1 Visits', 'Q-2 Visits',
        'Age', 'Distance_From_Prop', 'PD_Program',
        'Theo_Trend', 'Theo_Momentum', 'Visit_Trend',
        'Spend_Per_Visit_Q1', 'Spend_Per_Visit_Q2',
        'Theo_Volatility', 'Visit_Consistency',
        'Distance_Age_Interaction'
    ],
    'high': [
        'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
        'Q-1 Visits', 'Q-2 Visits',
        'Distance_From_Prop', 'PD_Program',
        'Theo_Trend', 'Theo_Momentum', 'Visit_Trend',
        'Spend_Per_Visit_Q1', 'Theo_Volatility',
        'Distance_Age_Interaction'
    ]
}

print("\n📋 Feature Sets by Segment:")
for seg, features in feature_sets.items():
    print(f"\n   {seg.upper()} ({len(features)} features):")
    for i, feat in enumerate(features, 1):
        print(f"      {i:2d}. {feat}")

# ============================================================
# SECTION 6: TRAIN SEGMENT-SPECIFIC MODELS
# ============================================================
print("\n" + "=" * 80)
print("STEP 5: TRAIN SPECIALIZED MODELS FOR EACH SEGMENT")
print("=" * 80)

print("""
🤖 MODEL TRAINING STRATEGY:
   
   1. ZERO segment: Predict very low values (most will stay at $0)
   2. LOW segment: Lighter regularization, focus on patterns
   3. MEDIUM segment: Standard XGBoost configuration
   4. HIGH segment: Deeper trees, capture complex patterns
""")

segment_models = {}
segment_results = {}

# Define hyperparameters for each segment
segment_params = {
    'zero': {
        'n_estimators': 200,
        'learning_rate': 0.05,
        'max_depth': 3,  # Shallow trees for simple patterns
        'min_child_weight': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'random_state': 42,
        'early_stopping_rounds': 20
    },
    'low': {
        'n_estimators': 300,
        'learning_rate': 0.05,
        'max_depth': 4,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'random_state': 42,
        'early_stopping_rounds': 20
    },
    'medium': {
        'n_estimators': 500,
        'learning_rate': 0.05,
        'max_depth': 5,  # Standard depth
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,
        'random_state': 42,
        'early_stopping_rounds': 20
    },
    'high': {
        'n_estimators': 500,
        'learning_rate': 0.03,  # Lower learning rate for stability
        'max_depth': 6,  # Deeper trees for complex patterns
        'min_child_weight': 2,  # Allow more fine-grained splits
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.2,  # More regularization (high variance in this segment)
        'random_state': 42,
        'early_stopping_rounds': 20
    }
}

print("\n" + "=" * 80)

# Train model for each segment
for segment in ['zero', 'low', 'medium', 'high']:
    print(f"\n🔧 Training {segment.upper()} Segment Model")
    print("-" * 80)
    
    # Get data for this segment
    train_seg = train_df[train_df['segment'] == segment].copy()
    test_seg = test_df[test_df['segment'] == segment].copy()
    
    if len(train_seg) < 100:
        print(f"   ⚠️ Skipping {segment} - insufficient training data ({len(train_seg)} samples)")
        continue
    
    # Prepare features and targets
    features = feature_sets[segment]
    X_train_seg = train_seg[features]
    y_train_seg = train_seg['ActualTheo']
    X_test_seg = test_seg[features]
    y_test_seg = test_seg['ActualTheo']
    
    print(f"   📊 Data: {len(X_train_seg):,} train, {len(X_test_seg):,} test")
    print(f"   🎯 Features: {len(features)}")
    print(f"   📈 Target range: ${y_train_seg.min():.2f} - ${y_train_seg.max():,.2f}")
    
    # Create validation set (last 20% of training data)
    split_idx = int(len(X_train_seg) * 0.8)
    X_train_fit = X_train_seg.iloc[:split_idx]
    y_train_fit = y_train_seg.iloc[:split_idx]
    X_val = X_train_seg.iloc[split_idx:]
    y_val = y_train_seg.iloc[split_idx:]
    
    # Train model
    model = xgb.XGBRegressor(**segment_params[segment], verbosity=0)
    
    eval_set = [(X_train_fit, y_train_fit), (X_val, y_val)]
    model.fit(
        X_train_fit, 
        y_train_fit,
        eval_set=eval_set,
        verbose=False
    )
    
    # Get best iteration
    best_iter = model.best_iteration if hasattr(model, 'best_iteration') else segment_params[segment]['n_estimators']
    print(f"   ✅ Training complete! Best iteration: {best_iter}")
    
    # Make predictions
    y_pred_seg = model.predict(X_test_seg)
    
    # Calculate metrics
    r2 = r2_score(y_test_seg, y_pred_seg)
    rmse = np.sqrt(mean_squared_error(y_test_seg, y_pred_seg))
    mae = mean_absolute_error(y_test_seg, y_pred_seg)
    
    # Calculate accuracy within tolerance
    errors = np.abs(y_test_seg - y_pred_seg)
    within_10pct = (errors <= (y_test_seg * 0.1)).sum() / len(y_test_seg) * 100
    within_20pct = (errors <= (y_test_seg * 0.2)).sum() / len(y_test_seg) * 100
    
    print(f"\n   📊 Performance:")
    print(f"      R² Score:      {r2:.4f}")
    print(f"      RMSE:          ${rmse:,.2f}")
    print(f"      MAE:           ${mae:,.2f}")
    print(f"      Within ±10%:   {within_10pct:.1f}%")
    print(f"      Within ±20%:   {within_20pct:.1f}%")
    
    # Store model and results
    segment_models[segment] = model
    segment_results[segment] = {
        'segment': segment,
        'n_train': len(X_train_seg),
        'n_test': len(X_test_seg),
        'n_features': len(features),
        'r2': r2,
        'rmse': rmse,
        'mae': mae,
        'within_10pct': within_10pct,
        'within_20pct': within_20pct,
        'best_iteration': best_iter,
        'predictions': y_pred_seg,
        'actuals': y_test_seg
    }

# ============================================================
# SECTION 7: COMPARE WITH SINGLE MODEL
# ============================================================
print("\n" + "=" * 80)
print("STEP 6: COMPARE SEGMENTED VS SINGLE MODEL")
print("=" * 80)

print("""
🎯 COMPARISON METHOD:
   We'll compare the segmented approach against a single model
   trained on ALL customers to see if specialization helps.
""")

# Train single model on all data
print("\n🤖 Training Single Model (baseline for comparison)...")
all_features = feature_sets['medium']  # Use full feature set
X_train_all = train_df[all_features]
y_train_all = train_df['ActualTheo']
X_test_all = test_df[all_features]
y_test_all = test_df['ActualTheo']

# Split for validation
split_idx = int(len(X_train_all) * 0.8)
X_train_fit = X_train_all.iloc[:split_idx]
y_train_fit = y_train_all.iloc[:split_idx]
X_val_all = X_train_all.iloc[split_idx:]
y_val_all = y_train_all.iloc[split_idx:]

single_model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    random_state=42,
    early_stopping_rounds=20,
    verbosity=0
)

eval_set = [(X_train_fit, y_train_fit), (X_val_all, y_val_all)]
single_model.fit(X_train_fit, y_train_fit, eval_set=eval_set, verbose=False)

# Predict with single model
y_pred_single = single_model.predict(X_test_all)

# Calculate single model metrics
single_r2 = r2_score(y_test_all, y_pred_single)
single_rmse = np.sqrt(mean_squared_error(y_test_all, y_pred_single))
single_mae = mean_absolute_error(y_test_all, y_pred_single)

print(f"✅ Single Model Performance:")
print(f"   R² Score: {single_r2:.4f}")
print(f"   RMSE:     ${single_rmse:,.2f}")
print(f"   MAE:      ${single_mae:,.2f}")

# Calculate segmented model overall performance
print("\n🔧 Calculating Segmented Model Overall Performance...")
all_predictions = []
all_actuals = []

for segment in ['zero', 'low', 'medium', 'high']:
    if segment in segment_results:
        all_predictions.extend(segment_results[segment]['predictions'])
        all_actuals.extend(segment_results[segment]['actuals'])

segmented_r2 = r2_score(all_actuals, all_predictions)
segmented_rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
segmented_mae = mean_absolute_error(all_actuals, all_predictions)

print(f"✅ Segmented Model Performance:")
print(f"   R² Score: {segmented_r2:.4f}")
print(f"   RMSE:     ${segmented_rmse:,.2f}")
print(f"   MAE:      ${segmented_mae:,.2f}")

# Calculate improvement
r2_improvement = ((segmented_r2 - single_r2) / single_r2) * 100
rmse_improvement = ((single_rmse - segmented_rmse) / single_rmse) * 100
mae_improvement = ((single_mae - segmented_mae) / single_mae) * 100

print("\n" + "=" * 80)
print("📊 IMPROVEMENT ANALYSIS")
print("=" * 80)

print(f"\n{'Metric':<20} {'Single Model':<15} {'Segmented':<15} {'Improvement':<15}")
print("-" * 70)
print(f"{'R² Score':<20} {single_r2:<15.4f} {segmented_r2:<15.4f} {r2_improvement:>+13.2f}%")
print(f"{'RMSE':<20} ${single_rmse:<14,.2f} ${segmented_rmse:<14,.2f} {rmse_improvement:>+13.2f}%")
print(f"{'MAE':<20} ${single_mae:<14,.2f} ${segmented_mae:<14,.2f} {mae_improvement:>+13.2f}%")

if r2_improvement > 0:
    print(f"\n🎉 SUCCESS! Segmentation improved R² by {r2_improvement:.2f}%")
else:
    print(f"\n⚠️ Segmentation did not improve overall performance")
    print(f"   Consider: Adjusting thresholds or segment-specific features")

# ============================================================
# SECTION 8: ANALYZE SEGMENT-SPECIFIC IMPROVEMENTS
# ============================================================
print("\n" + "=" * 80)
print("STEP 7: SEGMENT-SPECIFIC ANALYSIS")
print("=" * 80)

print("""
🔍 Let's see which segments benefited most from specialized models.
   We'll compare single model performance vs segmented for each group.
""")

print(f"\n{'Segment':<15} {'Count':<10} {'Seg R²':<12} {'Seg RMSE':<15} {'Features':<10}")
print("-" * 70)

for segment in ['zero', 'low', 'medium', 'high']:
    if segment in segment_results:
        res = segment_results[segment]
        print(f"{segment.upper():<15} {res['n_test']:<10,} {res['r2']:<12.4f} "
              f"${res['rmse']:<14,.2f} {res['n_features']:<10}")

# ============================================================
# SECTION 9: SAVE MODELS AND RESULTS
# ============================================================
print("\n" + "=" * 80)
print("STEP 8: SAVE MODELS AND RESULTS")
print("=" * 80)

# Save all segment models
segmentation_dir = models_dir / 'segmentation'
segmentation_dir.mkdir(exist_ok=True)

for segment, model in segment_models.items():
    model_path = segmentation_dir / f'xgboost_{segment}_segment.pkl'
    joblib.dump(model, model_path)
    print(f"✅ Saved {segment} model: {model_path}")

# Save single model for comparison
single_model_path = models_dir / 'xgboost_single_model.pkl'
joblib.dump(single_model, single_model_path)
print(f"✅ Saved single model: {single_model_path}")

# Save results summary
results_df = pd.DataFrame([
    {
        'model': 'Single Model',
        'segment': 'all',
        'n_test': len(y_test_all),
        'r2': single_r2,
        'rmse': single_rmse,
        'mae': single_mae
    }
] + [
    {
        'model': 'Segmented',
        'segment': res['segment'],
        'n_test': res['n_test'],
        'r2': res['r2'],
        'rmse': res['rmse'],
        'mae': res['mae']
    }
    for res in segment_results.values()
])

results_path = results_dir / 'segmentation_results.csv'
results_df.to_csv(results_path, index=False)
print(f"✅ Saved results: {results_path}")

# Save detailed comparison
comparison_df = pd.DataFrame({
    'Model': ['Single', 'Segmented'],
    'R2': [single_r2, segmented_r2],
    'RMSE': [single_rmse, segmented_rmse],
    'MAE': [single_mae, segmented_mae],
    'R2_Improvement_%': [0, r2_improvement],
    'RMSE_Improvement_%': [0, rmse_improvement]
})

comparison_path = results_dir / 'segmentation_comparison.csv'
comparison_df.to_csv(comparison_path, index=False)
print(f"✅ Saved comparison: {comparison_path}")

# ============================================================
# SECTION 10: CREATE VISUALIZATIONS
# ============================================================
print("\n" + "=" * 80)
print("STEP 9: CREATE VISUALIZATIONS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Customer Segmentation Analysis', fontsize=16, fontweight='bold')

# Plot 1: Segment Distribution
ax1 = axes[0, 0]
segment_counts = test_df['segment'].value_counts().sort_index()
colors = ['#ff6b6b', '#feca57', '#48dbfb', '#1dd1a1']
bars = ax1.bar(range(len(segment_counts)), segment_counts.values, color=colors, alpha=0.7, edgecolor='black')
ax1.set_xticks(range(len(segment_counts)))
ax1.set_xticklabels([s.upper() for s in segment_counts.index], fontsize=12)
ax1.set_ylabel('Number of Customers', fontsize=12)
ax1.set_title('Customer Segment Distribution (Test Set)', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height):,}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 2: R² by Segment
ax2 = axes[0, 1]
segments = list(segment_results.keys())
r2_scores = [segment_results[seg]['r2'] for seg in segments]
bars = ax2.bar(range(len(segments)), r2_scores, color=colors[:len(segments)], alpha=0.7, edgecolor='black')
ax2.axhline(y=single_r2, color='red', linestyle='--', linewidth=2, label=f'Single Model ({single_r2:.3f})')
ax2.set_xticks(range(len(segments)))
ax2.set_xticklabels([s.upper() for s in segments], fontsize=12)
ax2.set_ylabel('R² Score', fontsize=12)
ax2.set_title('R² Score by Segment', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

# Plot 3: RMSE by Segment
ax3 = axes[1, 0]
rmse_scores = [segment_results[seg]['rmse'] for seg in segments]
bars = ax3.bar(range(len(segments)), rmse_scores, color=colors[:len(segments)], alpha=0.7, edgecolor='black')
ax3.axhline(y=single_rmse, color='red', linestyle='--', linewidth=2, label=f'Single Model (${single_rmse:,.0f})')
ax3.set_xticks(range(len(segments)))
ax3.set_xticklabels([s.upper() for s in segments], fontsize=12)
ax3.set_ylabel('RMSE ($)', fontsize=12)
ax3.set_title('RMSE by Segment', fontsize=14, fontweight='bold')
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'${height:,.0f}',
             ha='center', va='bottom', fontsize=9, fontweight='bold')

# Plot 4: Overall Comparison
ax4 = axes[1, 1]
metrics = ['R²', 'RMSE', 'MAE']
single_values = [single_r2, single_rmse/1000, single_mae/1000]  # Scale RMSE/MAE to thousands
segmented_values = [segmented_r2, segmented_rmse/1000, segmented_mae/1000]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax4.bar(x - width/2, single_values, width, label='Single Model', color='#ff6b6b', alpha=0.7, edgecolor='black')
bars2 = ax4.bar(x + width/2, segmented_values, width, label='Segmented Models', color='#1dd1a1', alpha=0.7, edgecolor='black')

ax4.set_ylabel('Value', fontsize=12)
ax4.set_title('Single vs Segmented Model Comparison', fontsize=14, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(metrics, fontsize=12)
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.3f}',
                 ha='center', va='bottom', fontsize=9)

plt.tight_layout()
viz_path = results_dir / 'segmentation_analysis.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Visualizations saved: {viz_path}")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("✅ CUSTOMER SEGMENTATION COMPLETE!")
print("=" * 80)

print(f"""
📊 SUMMARY:
   
   ✅ Created 4 customer segments based on spending level
   ✅ Trained specialized XGBoost models for each segment
   ✅ Compared against single unified model
   
   RESULTS:
   Single Model:    R² = {single_r2:.4f}, RMSE = ${single_rmse:,.2f}
   Segmented Model: R² = {segmented_r2:.4f}, RMSE = ${segmented_rmse:,.2f}
   Improvement:     {r2_improvement:+.2f}% R², {rmse_improvement:+.2f}% RMSE
   
   📁 Saved:
   - Models: {segmentation_dir}
   - Results: {results_path}
   - Visualizations: {viz_path}

🎯 KEY INSIGHTS:
""")

# Provide insights based on results
if r2_improvement > 2:
    print("   🎉 Excellent! Segmentation provided significant improvement.")
    print("   → Different customer types have distinct patterns")
    print("   → Specialized models capture these patterns better")
elif r2_improvement > 0:
    print("   ✅ Good! Segmentation provided modest improvement.")
    print("   → Some benefit from specialized models")
    print("   → Consider refining segment thresholds or features")
else:
    print("   ⚠️ Segmentation did not improve performance.")
    print("   → Customer behavior may be more uniform than expected")
    print("   → Single model already captures the patterns well")
    print("   → Try different segmentation strategies (behavioral vs monetary)")

print(f"""
🚀 NEXT STEPS:
   1. Review segment-specific model performance
   2. Analyze feature importance within each segment
   3. Consider hyperparameter tuning for each segment
   4. Combine with ensemble methods for further improvement
   
   Run next: Hyperparameter tuning or ensemble methods
""")

print("=" * 80)
