# ============================================================
# SHAP EXPLAINABILITY ANALYSIS FOR XGBOOST MODELS
# Feature Importance, Individual Predictions, Tier-Specific Insights
# Phase 4: Model Explainability & Business Insights
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import xgboost as xgb
warnings.filterwarnings('ignore')

print("=" * 80)
print("SHAP EXPLAINABILITY ANALYSIS")
print("Feature Importance, Individual Predictions, Tier Insights")
print("=" * 80)

# ============================================================
# SECTION 1: SETUP & LOAD DATA
# ============================================================
# WHY: Establish file paths, load models, and prepare data for SHAP analysis

print("\n" + "=" * 80)
print("SECTION 1: SETUP & LOAD DATA")
print("=" * 80)

# Set up paths
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results' / 'shap_analysis'
models_dir = project_root / 'models'

# Create SHAP results directory
results_dir.mkdir(parents=True, exist_ok=True)
print(f"✅ Results directory created: {results_dir}")

# Load the main dataset with customer tiers
# WHY: Need data with tier assignments and features for SHAP analysis
df = pd.read_csv(data_dir / 'processed_data_customer_tiers.csv')
print(f"✅ Dataset loaded: {len(df):,} records")

# Define features and target
# WHY: Must match exact features used in model training
feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']
target = 'ActualTheo'

# Create time index for proper splitting
# WHY: Ensure test data is from future quarters (consistency with training)
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

# Split to test data only (Q8, representing future)
# WHY: SHAP analysis on test data shows real-world predictions
test_df = df[df['time_index'] > 7].copy()
print(f"✅ Test data extracted: {len(test_df):,} records from Q8")

# Load trained 2-tier models
# WHY: Need models to generate predictions and SHAP values
whale_model = joblib.load(models_dir / '2tier' / 'whale_model_simple.pkl')
others_model = joblib.load(models_dir / '2tier' / 'others_model_simple.pkl')
print(f"✅ Models loaded: Whale and Others tier models")

# Separate data by tier for analysis (2-tier: Whale vs Others)
# WHY: Need to analyze each tier separately (different patterns)
# Convert 4-tier to 2-tier: Whale vs Others (Low + Mid + High)
test_df['Tier_2'] = test_df['Customer_Tier'].apply(lambda x: 'Whale' if x == 'Whale' else 'Others')
whale_test = test_df[test_df['Tier_2'] == 'Whale'].copy()
others_test = test_df[test_df['Tier_2'] == 'Others'].copy()

print(f"\n📊 Test Data Distribution:")
print(f" Whale tier: {len(whale_test):,} records ({len(whale_test)/len(test_df)*100:.1f}%)")
print(f" Others tier: {len(others_test):,} records ({len(others_test)/len(test_df)*100:.1f}%)")

# Prepare feature matrices
# WHY: SHAP and models need data in correct format
X_whale = whale_test[feature_cols]
y_whale = whale_test[target]

X_others = others_test[feature_cols]
y_others = others_test[target]

print(f"✅ Feature matrices prepared")

# ============================================================
# SECTION 2: CREATE SHAP EXPLAINERS
# ============================================================
# WHY: SHAP explainer calculates Shapley values (feature contributions)
# TreeExplainer is optimized for tree-based models like XGBoost

print("\n" + "=" * 80)
print("SECTION 2: CREATE SHAP EXPLAINERS")
print("=" * 80)

print("\n🔄 Creating SHAP explainer for Whale tier model...")
# WHY: Explainer learns model structure to calculate contributions
explainer_whale = shap.TreeExplainer(whale_model)
print(f"✅ Whale explainer created")
whale_base = explainer_whale.expected_value[0] if isinstance(explainer_whale.expected_value, np.ndarray) else explainer_whale.expected_value
print(f"   Expected base value (average prediction): ${whale_base:,.2f}")

print("\n🔄 Creating SHAP explainer for Others tier model...")
explainer_others = shap.TreeExplainer(others_model)
print(f"✅ Others explainer created")
others_base = explainer_others.expected_value[0] if isinstance(explainer_others.expected_value, np.ndarray) else explainer_others.expected_value
print(f"   Expected base value (average prediction): ${others_base:,.2f}")

# ============================================================
# SECTION 3: CALCULATE SHAP VALUES
# ============================================================
# WHY: SHAP values = contribution of each feature to each prediction
# This is computationally intensive; sampling improves speed

print("\n" + "=" * 80)
print("SECTION 3: CALCULATE SHAP VALUES")
print("=" * 80)

# Sample for efficiency (SHAP calculation is slow)
# WHY: Calculating SHAP for all records takes too long; sample represents full distribution
sample_size = min(5000, len(X_whale))  # Min of 5000 or all data
sample_whale = np.random.choice(len(X_whale), sample_size, replace=False)
X_whale_sample = X_whale.iloc[sample_whale].reset_index(drop=True)
y_whale_sample = y_whale.iloc[sample_whale].reset_index(drop=True)

sample_size_others = min(5000, len(X_others))
sample_others = np.random.choice(len(X_others), sample_size_others, replace=False)
X_others_sample = X_others.iloc[sample_others].reset_index(drop=True)
y_others_sample = y_others.iloc[sample_others].reset_index(drop=True)

print(f"\n🔄 Computing SHAP values for Whale tier...")
print(f"   Processing {len(X_whale_sample):,} samples...")
# WHY: shap_values[i][j] = contribution of feature j to prediction i
shap_values_whale = explainer_whale.shap_values(X_whale_sample)
print(f"✅ Whale SHAP values computed: shape {np.array(shap_values_whale).shape}")

print(f"\n🔄 Computing SHAP values for Others tier...")
print(f"   Processing {len(X_others_sample):,} samples...")
shap_values_others = explainer_others.shap_values(X_others_sample)
print(f"✅ Others SHAP values computed: shape {np.array(shap_values_others).shape}")

# ============================================================
# SECTION 4: GLOBAL FEATURE IMPORTANCE (BAR PLOTS)
# ============================================================
# WHY: Shows which features have strongest influence across all predictions
# Ranking helps identify key business drivers

print("\n" + "=" * 80)
print("SECTION 4: GLOBAL FEATURE IMPORTANCE")
print("=" * 80)

print("\n📊 Creating global feature importance plots...")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Whale tier importance
print("   Plotting Whale tier feature importance...")
# WHY: plot_type="bar" shows mean absolute SHAP values
shap.summary_plot(shap_values_whale, X_whale_sample, 
                  plot_type="bar", show=False)
plt.sca(axes[0])
axes[0].set_title("Whale Tier: Global Feature Importance", fontsize=14, fontweight='bold')
axes[0].set_xlabel("Mean |SHAP value|", fontsize=12)

# Others tier importance
print("   Plotting Others tier feature importance...")
shap.summary_plot(shap_values_others, X_others_sample,
                  plot_type="bar", show=False)
plt.sca(axes[1])
axes[1].set_title("Others Tier: Global Feature Importance", fontsize=14, fontweight='bold')
axes[1].set_xlabel("Mean |SHAP value|", fontsize=12)

plt.tight_layout()
importance_path = results_dir / 'shap_01_global_feature_importance.png'
plt.savefig(importance_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {importance_path.name}")

# ============================================================
# SECTION 5: BEESWARM PLOTS (Feature Effects)
# ============================================================
# WHY: Shows direction of effect (push prediction up vs down)
# Each dot = one prediction; horizontal position = magnitude; color = feature value

print("\n" + "=" * 80)
print("SECTION 5: BEESWARM SUMMARY PLOTS")
print("=" * 80)

print("\n🎨 Creating beeswarm plots (feature impact distribution)...")

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Whale tier beeswarm
print("   Creating Whale tier beeswarm plot...")
# WHY: Visual shows how each feature pushes predictions
shap.summary_plot(shap_values_whale, X_whale_sample,
                  plot_type="violin", show=False, max_display=8)
plt.sca(axes[0])
axes[0].set_title("Whale Tier: Feature Impact Distribution", fontsize=14, fontweight='bold')

# Others tier beeswarm
print("   Creating Others tier beeswarm plot...")
shap.summary_plot(shap_values_others, X_others_sample,
                  plot_type="violin", show=False, max_display=8)
plt.sca(axes[1])
axes[1].set_title("Others Tier: Feature Impact Distribution", fontsize=14, fontweight='bold')

plt.tight_layout()
beeswarm_path = results_dir / 'shap_02_beeswarm_summary_plots.png'
plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {beeswarm_path.name}")

# ============================================================
# SECTION 6: DEPENDENCE PLOTS (Feature Relationships)
# ============================================================
# WHY: Shows HOW each feature's effect changes with its own value
# Reveals non-linear relationships (e.g., diminishing returns)

print("\n" + "=" * 80)
print("SECTION 6: DEPENDENCE PLOTS")
print("=" * 80)

print("\n🔗 Creating dependence plots for top 4 features...")

# Get top 4 features by importance
def get_top_features(shap_vals, X_data, n=4):
    # WHY: Calculate mean absolute SHAP contribution per feature
    mean_shap = np.abs(shap_vals).mean(axis=0)
    top_indices = np.argsort(mean_shap)[-n:][::-1]
    return [X_data.columns[i] for i in top_indices]

top_features_whale = get_top_features(shap_values_whale, X_whale_sample, n=4)
top_features_others = get_top_features(shap_values_others, X_others_sample, n=4)

# Create dependence plots for whale tier
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Whale Tier: Feature Dependence Plots', fontsize=16, fontweight='bold')

for idx, feature in enumerate(top_features_whale):
    ax = axes[idx // 2, idx % 2]
    plt.sca(ax)
    # WHY: Dependence plot shows individual samples
    # X-axis: feature value, Y-axis: SHAP contribution
    shap.dependence_plot(feature, shap_values_whale, X_whale_sample,
                        show=False, ax=ax)
    ax.set_title(f"{feature} Impact on Whale Customers", fontweight='bold')

plt.tight_layout()
dependence_whale_path = results_dir / 'shap_03a_dependence_whale.png'
plt.savefig(dependence_whale_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {dependence_whale_path.name}")

# Create dependence plots for others tier
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Others Tier: Feature Dependence Plots', fontsize=16, fontweight='bold')

for idx, feature in enumerate(top_features_others):
    ax = axes[idx // 2, idx % 2]
    plt.sca(ax)
    shap.dependence_plot(feature, shap_values_others, X_others_sample,
                        show=False, ax=ax)
    ax.set_title(f"{feature} Impact on Regular Customers", fontweight='bold')

plt.tight_layout()
dependence_others_path = results_dir / 'shap_03b_dependence_others.png'
plt.savefig(dependence_others_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {dependence_others_path.name}")

# ============================================================
# SECTION 7: INDIVIDUAL PREDICTION EXPLANATIONS (WATERFALL)
# ============================================================
# WHY: Show exactly WHY model made THAT prediction for THAT customer
# Most transparent and business-friendly explanation

print("\n" + "=" * 80)
print("SECTION 7: INDIVIDUAL PREDICTION EXPLANATIONS")
print("=" * 80)

print("\n👤 Creating waterfall plots for sample customers...")

# Select diverse sample customers (high, medium, low predictions)
def select_diverse_samples(y_pred, n_samples=3):
    # WHY: Show range of predictions (low/med/high) for diverse insights
    indices = []
    sorted_indices = np.argsort(y_pred)
    
    # Select low prediction
    indices.append(sorted_indices[0])
    # Select median prediction
    indices.append(sorted_indices[len(sorted_indices)//2])
    # Select high prediction
    indices.append(sorted_indices[-1])
    
    return indices

# Whale tier sample explanations
whale_pred = whale_model.predict(X_whale_sample)
whale_samples = select_diverse_samples(whale_pred, n_samples=3)

print(f"\n   Creating Whale tier individual explanations...")
fig, axes = plt.subplots(3, 1, figsize=(12, 12))
fig.suptitle('Whale Tier: Individual Prediction Explanations (Waterfall)', 
             fontsize=14, fontweight='bold')

for plot_idx, sample_idx in enumerate(whale_samples):
    # WHY: Create Explanation object with SHAP values, base value, and feature values
    base_val = explainer_whale.expected_value[0] if isinstance(explainer_whale.expected_value, np.ndarray) else explainer_whale.expected_value
    sample_shap = shap.Explanation(
        values=shap_values_whale[sample_idx],
        base_values=base_val,
        data=X_whale_sample.iloc[sample_idx].values,
        feature_names=X_whale_sample.columns.tolist()
    )
    
    plt.sca(axes[plot_idx])
    shap.waterfall_plot(sample_shap, show=False)
    
    # Add annotation with actual vs predicted
    actual = y_whale_sample.iloc[sample_idx]
    pred = whale_pred[sample_idx]
    error = abs(actual - pred)
    error_pct = (error / actual * 100) if actual > 0 else 0
    
    title = f"Customer {sample_idx}: Predicted ${pred:,.0f} | Actual ${actual:,.0f} | Error: ${error:,.0f} ({error_pct:.1f}%)"
    axes[plot_idx].set_title(title, fontweight='bold', fontsize=11)

plt.tight_layout()
waterfall_whale_path = results_dir / 'shap_04a_waterfall_whale.png'
plt.savefig(waterfall_whale_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {waterfall_whale_path.name}")

# Others tier sample explanations
others_pred = others_model.predict(X_others_sample)
others_samples = select_diverse_samples(others_pred, n_samples=3)

print(f"   Creating Others tier individual explanations...")
fig, axes = plt.subplots(3, 1, figsize=(12, 12))
fig.suptitle('Others Tier: Individual Prediction Explanations (Waterfall)',
             fontsize=14, fontweight='bold')

for plot_idx, sample_idx in enumerate(others_samples):
    base_val = explainer_others.expected_value[0] if isinstance(explainer_others.expected_value, np.ndarray) else explainer_others.expected_value
    sample_shap = shap.Explanation(
        values=shap_values_others[sample_idx],
        base_values=base_val,
        data=X_others_sample.iloc[sample_idx].values,
        feature_names=X_others_sample.columns.tolist()
    )
    
    plt.sca(axes[plot_idx])
    shap.waterfall_plot(sample_shap, show=False)
    
    actual = y_others_sample.iloc[sample_idx]
    pred = others_pred[sample_idx]
    error = abs(actual - pred)
    error_pct = (error / actual * 100) if actual > 0 else 0
    
    title = f"Customer {sample_idx}: Predicted ${pred:,.0f} | Actual ${actual:,.0f} | Error: ${error:,.0f} ({error_pct:.1f}%)"
    axes[plot_idx].set_title(title, fontweight='bold', fontsize=11)

plt.tight_layout()
waterfall_others_path = results_dir / 'shap_04b_waterfall_others.png'
plt.savefig(waterfall_others_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {waterfall_others_path.name}")

# ============================================================
# SECTION 8: TIER-SPECIFIC INSIGHTS & COMPARISON
# ============================================================
# WHY: Quantify differences in how tiers are modeled
# Business-friendly summary of what drives each tier

print("\n" + "=" * 80)
print("SECTION 8: TIER-SPECIFIC INSIGHTS")
print("=" * 80)

# Calculate mean absolute SHAP values for each tier
mean_shap_whale = np.abs(shap_values_whale).mean(axis=0)
mean_shap_others = np.abs(shap_values_others).mean(axis=0)

# Create DataFrame for comparison
# WHY: Quantify feature importance differences
shap_comparison = pd.DataFrame({
    'Feature': feature_cols,
    'Whale Importance': mean_shap_whale,
    'Others Importance': mean_shap_others,
    'Whale Rank': np.argsort(-mean_shap_whale) + 1,
    'Others Rank': np.argsort(-mean_shap_others) + 1
}).sort_values('Whale Importance', ascending=False)

# Add percentage contributions
total_whale = mean_shap_whale.sum()
total_others = mean_shap_others.sum()
shap_comparison['Whale %'] = (shap_comparison['Whale Importance'] / total_whale * 100).round(2)
shap_comparison['Others %'] = (shap_comparison['Others Importance'] / total_others * 100).round(2)

print("\n📊 Feature Importance Comparison:")
print(shap_comparison.to_string(index=False))

# Save to CSV
comparison_path = results_dir / 'shap_05_tier_comparison.csv'
shap_comparison.to_csv(comparison_path, index=False)
print(f"\n✅ Comparison saved: {comparison_path.name}")

# Create visualization
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(feature_cols))
width = 0.35

# Normalize for comparison (percentage contribution)
whale_pct = shap_comparison['Whale %'].values
others_pct = shap_comparison['Others %'].values

bars1 = ax.bar(x - width/2, whale_pct, width, label='Whale Tier', color='#C73E1D', alpha=0.8)
bars2 = ax.bar(x + width/2, others_pct, width, label='Others Tier', color='#2E86AB', alpha=0.8)

ax.set_xlabel('Features', fontweight='bold', fontsize=12)
ax.set_ylabel('% Contribution to Model Decisions', fontweight='bold', fontsize=12)
ax.set_title('Tier-Specific Feature Importance Comparison', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(feature_cols, rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}%',
               ha='center', va='bottom', fontsize=9)

plt.tight_layout()
comparison_plot_path = results_dir / 'shap_06_tier_importance_comparison.png'
plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {comparison_plot_path.name}")

# ============================================================
# SECTION 9: CUSTOMER SEGMENTATION STRATEGY
# ============================================================
# WHY: Use SHAP to identify customer decision drivers
# Enables targeted business strategies per segment

print("\n" + "=" * 80)
print("SECTION 9: CUSTOMER SEGMENTATION STRATEGY")
print("=" * 80)

print("\n🎯 Analyzing customer segments by decision driver...")

# For each test customer, identify TOP driver
def identify_top_driver(shap_vals, X_data, feature_names):
    # WHY: Each customer influenced most by specific features
    # Top driver = feature with highest absolute SHAP contribution
    top_drivers = []
    top_contributions = []
    
    for i in range(len(shap_vals)):
        top_idx = np.argmax(np.abs(shap_vals[i]))
        top_drivers.append(feature_names[top_idx])
        top_contributions.append(shap_vals[i][top_idx])
    
    return top_drivers, top_contributions

# Whale tier segmentation
whale_drivers, whale_contrib = identify_top_driver(
    shap_values_whale, X_whale_sample, feature_cols
)

whale_segment_df = pd.DataFrame({
    'tier': 'Whale',
    'top_driver': whale_drivers,
    'driver_contribution': whale_contrib,
    'predicted_theo': whale_pred,
    'actual_theo': y_whale_sample.values
})

# Others tier segmentation
others_drivers, others_contrib = identify_top_driver(
    shap_values_others, X_others_sample, feature_cols
)

others_segment_df = pd.DataFrame({
    'tier': 'Others',
    'top_driver': others_drivers,
    'driver_contribution': others_contrib,
    'predicted_theo': others_pred,
    'actual_theo': y_others_sample.values
})

# Combine
all_segments = pd.concat([whale_segment_df, others_segment_df], ignore_index=True)

# Group by tier and driver to get segment statistics
segment_stats = all_segments.groupby(['tier', 'top_driver']).agg({
    'top_driver': 'count',  # Count of customers
    'predicted_theo': 'mean',
    'actual_theo': 'mean',
    'driver_contribution': ['mean', 'std']
}).round(2)

segment_stats.columns = ['Customer_Count', 'Avg_Predicted_Theo', 'Avg_Actual_Theo',
                         'Avg_Driver_Contribution', 'Std_Driver_Contribution']
segment_stats = segment_stats.sort_values('Customer_Count', ascending=False)

print("\n📊 Customer Segments by Primary Decision Driver:")
print(segment_stats)

# Save segmentation
segmentation_path = results_dir / 'shap_07_customer_segments.csv'
segment_stats.to_csv(segmentation_path)
print(f"\n✅ Segmentation saved: {segmentation_path.name}")

# Visualize segmentation
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Whale segmentation
whale_segs = whale_segment_df['top_driver'].value_counts()
axes[0].barh(whale_segs.index, whale_segs.values, color='#C73E1D', alpha=0.8)
axes[0].set_xlabel('# Customers', fontweight='bold')
axes[0].set_title('Whale Tier: Customer Segments by Decision Driver', fontweight='bold')
axes[0].grid(axis='x', alpha=0.3)
for i, v in enumerate(whale_segs.values):
    axes[0].text(v + 10, i, str(int(v)), va='center', fontweight='bold')

# Others segmentation
others_segs = others_segment_df['top_driver'].value_counts()
axes[1].barh(others_segs.index, others_segs.values, color='#2E86AB', alpha=0.8)
axes[1].set_xlabel('# Customers', fontweight='bold')
axes[1].set_title('Others Tier: Customer Segments by Decision Driver', fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)
for i, v in enumerate(others_segs.values):
    axes[1].text(v + 50, i, str(int(v)), va='center', fontweight='bold')

plt.tight_layout()
segmentation_plot_path = results_dir / 'shap_08_customer_segments_plot.png'
plt.savefig(segmentation_plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {segmentation_plot_path.name}")

# ============================================================
# SECTION 10: BUSINESS STRATEGY RECOMMENDATIONS
# ============================================================
# WHY: Translate SHAP insights into actionable business recommendations

print("\n" + "=" * 80)
print("SECTION 10: BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 80)

# Create comprehensive report
report = []
report.append("=" * 80)
report.append("SHAP ANALYSIS: BUSINESS INSIGHTS & RECOMMENDATIONS")
report.append("=" * 80)
report.append("")

report.append("1. GLOBAL FEATURE IMPORTANCE")
report.append("-" * 80)
report.append("\nWHALE TIER (High-Value Customers):")
for idx, row in shap_comparison.head(3).iterrows():
    report.append(f"  {row['Whale Rank']:.0f}. {row['Feature']}: {row['Whale %']:.1f}% of decisions")
report.append("\nOTHERS TIER (Regular Customers):")
for idx, row in shap_comparison.nlargest(3, 'Others %').iterrows():
    report.append(f"  {row['Others Rank']:.0f}. {row['Feature']}: {row['Others %']:.1f}% of decisions")

report.append("\n\n2. KEY DIFFERENCES BETWEEN TIERS")
report.append("-" * 80)

# Find biggest differences
shap_comparison['Importance_Diff'] = abs(shap_comparison['Whale %'] - shap_comparison['Others %'])
biggest_diffs = shap_comparison.nlargest(3, 'Importance_Diff')

for idx, row in biggest_diffs.iterrows():
    diff = row['Whale %'] - row['Others %']
    report.append(f"\n{row['Feature']}:")
    report.append(f"  Whale: {row['Whale %']:.1f}% | Others: {row['Others %']:.1f}% (Diff: {diff:+.1f}%)")
    
    if abs(diff) > 5:
        if diff > 0:
            report.append(f"  → Whale customers MORE sensitive to {row['Feature']}")
        else:
            report.append(f"  → Regular customers MORE sensitive to {row['Feature']}")

report.append("\n\n3. BUSINESS RECOMMENDATIONS BY SEGMENT")
report.append("-" * 80)

# Whale recommendations
report.append("\nWHALE CUSTOMERS:")
whale_top_feature = shap_comparison.iloc[0]['Feature']
report.append(f"  Primary Driver: {whale_top_feature}")
report.append(f"  Strategy: Focus on {whale_top_feature} metrics for VIP retention")
report.append(f"  Action: Create premium programs that highlight {whale_top_feature} benefits")

# Others recommendations
report.append("\nREGULAR CUSTOMERS:")
others_sorted = shap_comparison.sort_values('Others %', ascending=False)
others_top_feature = others_sorted.iloc[0]['Feature']
report.append(f"  Primary Driver: {others_top_feature}")
report.append(f"  Strategy: Mass-market approach emphasizing {others_top_feature}")
report.append(f"  Action: Create scalable programs leveraging {others_top_feature}")

# Customer segment recommendations
report.append("\n\n4. CUSTOMER SEGMENT STRATEGIES")
report.append("-" * 80)

for tier in ['Whale', 'Others']:
    report.append(f"\n{tier.upper()} TIER SEGMENTS:")
    tier_segs = segment_stats.loc[tier]
    
    for driver_name, row in tier_segs.iterrows():
        count = int(row['Customer_Count'])
        avg_value = row['Avg_Predicted_Theo']
        report.append(f"\n  {driver_name}-Driven Segment:")
        report.append(f"    Size: {count} customers")
        report.append(f"    Avg Predicted Value: ${avg_value:,.0f}")
        report.append(f"    Strategy: Target this segment with {driver_name}-focused offers")

report.append("\n\n5. MODEL INTERPRETATION NOTES")
report.append("-" * 80)
whale_base_val = explainer_whale.expected_value[0] if isinstance(explainer_whale.expected_value, np.ndarray) else explainer_whale.expected_value
report.append(f"\nWhale Tier Model:")
report.append(f"  Base Value: ${whale_base_val:,.0f}")
report.append(f"  Interpretation: Average Whale customer value")
report.append(f"  Sample Size: {len(X_whale_sample):,} customers analyzed")

others_base_val = explainer_others.expected_value[0] if isinstance(explainer_others.expected_value, np.ndarray) else explainer_others.expected_value
report.append(f"\nOthers Tier Model:")
report.append(f"  Base Value: ${others_base_val:,.0f}")
report.append(f"  Interpretation: Average regular customer value")
report.append(f"  Sample Size: {len(X_others_sample):,} customers analyzed")

report.append("\n" + "=" * 80)

# Save report
report_text = "\n".join(report)
report_path = results_dir / 'shap_09_business_insights_report.txt'
with open(report_path, 'w') as f:
    f.write(report_text)

print("\n" + report_text)
print(f"\n✅ Report saved: {report_path.name}")

# ============================================================
# SECTION 11: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("✅ SHAP ANALYSIS COMPLETE")
print("=" * 80)

print(f"\n📁 Output Files Generated:")
print(f"  1. shap_01_global_feature_importance.png")
print(f"  2. shap_02_beeswarm_summary_plots.png")
print(f"  3. shap_03a_dependence_whale.png")
print(f"  4. shap_03b_dependence_others.png")
print(f"  5. shap_04a_waterfall_whale.png (Individual predictions)")
print(f"  6. shap_04b_waterfall_others.png (Individual predictions)")
print(f"  7. shap_05_tier_comparison.csv")
print(f"  8. shap_06_tier_importance_comparison.png")
print(f"  9. shap_07_customer_segments.csv")
print(f"  10. shap_08_customer_segments_plot.png")
print(f"  11. shap_09_business_insights_report.txt")

print(f"\n📍 Location: {results_dir}")

print(f"\n🎯 Key Takeaways:")
print(f"  ✅ Global feature importance identified")
print(f"  ✅ Individual prediction explanations generated")
print(f"  ✅ Tier-specific insights extracted")
print(f"  ✅ Customer segments identified by decision driver")
print(f"  ✅ Actionable business recommendations provided")

print(f"\n🔜 Next Steps:")
print(f"  1. Share SHAP visualizations with stakeholders")
print(f"  2. Use individual explanations for customer communications")
print(f"  3. Implement segment-specific marketing strategies")
print(f"  4. Monitor model performance and reexplain quarterly")

print("\n" + "=" * 80)
