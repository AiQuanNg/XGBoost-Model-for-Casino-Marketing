"""
SHAP Feature Importance Analysis
Simple, focused script to show global feature importance for 2-tier models
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SHAP FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# ============================================================
# SETUP PATHS
# ============================================================
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
models_dir = project_root / 'models' / '2tier'
results_dir = project_root / 'results' / 'shap_analysis'

# Create results directory
results_dir.mkdir(parents=True, exist_ok=True)
print(f"\n📁 Results will be saved to: {results_dir}")

# ============================================================
# LOAD DATA
# ============================================================
print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

df = pd.read_csv(data_dir / 'processed_data_customer_tiers.csv')
print(f"✅ Dataset loaded: {len(df):,} records")

# Define features
feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

# Create time index and extract Q8 test data
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']
test_df = df[df['time_index'] > 7].copy()
print(f"✅ Test data (Q8): {len(test_df):,} records")

# Separate by tier (2-tier: Whale vs Others)
test_df['Tier_2'] = test_df['Customer_Tier'].apply(lambda x: 'Whale' if x == 'Whale' else 'Others')
whale_test = test_df[test_df['Tier_2'] == 'Whale']
others_test = test_df[test_df['Tier_2'] == 'Others']

print(f"\n📊 Test Data by Tier:")
print(f"   Whale:  {len(whale_test):,} records ({len(whale_test)/len(test_df)*100:.1f}%)")
print(f"   Others: {len(others_test):,} records ({len(others_test)/len(test_df)*100:.1f}%)")

# Prepare feature matrices
X_whale = whale_test[feature_cols]
X_others = others_test[feature_cols]

# ============================================================
# LOAD MODELS
# ============================================================
print("\n" + "=" * 80)
print("LOADING MODELS")
print("=" * 80)

whale_model = joblib.load(models_dir / 'whale_model_simple.pkl')
others_model = joblib.load(models_dir / 'others_model_simple.pkl')
print(f"✅ Whale model loaded")
print(f"✅ Others model loaded")

# ============================================================
# CREATE SHAP EXPLAINERS
# ============================================================
print("\n" + "=" * 80)
print("CREATING SHAP EXPLAINERS")
print("=" * 80)

print("🔄 Creating Whale tier explainer...")
explainer_whale = shap.TreeExplainer(whale_model)
print("✅ Whale explainer created")

print("🔄 Creating Others tier explainer...")
explainer_others = shap.TreeExplainer(others_model)
print("✅ Others explainer created")

# ============================================================
# CALCULATE SHAP VALUES
# ============================================================
print("\n" + "=" * 80)
print("CALCULATING SHAP VALUES")
print("=" * 80)

# Sample data for faster computation
print(f"\n🔄 Computing SHAP values for Whale tier ({len(X_whale):,} samples)...")
shap_values_whale = explainer_whale.shap_values(X_whale)
print(f"✅ Whale SHAP values computed")

sample_size = min(5000, len(X_others))
X_others_sample = X_others.sample(n=sample_size, random_state=42)
print(f"\n🔄 Computing SHAP values for Others tier ({sample_size:,} samples)...")
shap_values_others = explainer_others.shap_values(X_others_sample)
print(f"✅ Others SHAP values computed")

# ============================================================
# GLOBAL FEATURE IMPORTANCE
# ============================================================
print("\n" + "=" * 80)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# Calculate mean absolute SHAP values
mean_shap_whale = np.abs(shap_values_whale).mean(axis=0)
mean_shap_others = np.abs(shap_values_others).mean(axis=0)

# Create comparison DataFrame
total_whale = mean_shap_whale.sum()
total_others = mean_shap_others.sum()

importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Whale_Importance': mean_shap_whale,
    'Others_Importance': mean_shap_others,
    'Whale_%': (mean_shap_whale / total_whale * 100).round(2),
    'Others_%': (mean_shap_others / total_others * 100).round(2),
    'Whale_Rank': np.argsort(-mean_shap_whale) + 1,
    'Others_Rank': np.argsort(-mean_shap_others) + 1
})

# Sort by Whale importance
importance_df = importance_df.sort_values('Whale_Importance', ascending=False)

print("\n📊 Feature Importance Comparison:")
print("=" * 80)
print(importance_df.to_string(index=False))

# Save to CSV
csv_path = results_dir / 'feature_importance_comparison.csv'
importance_df.to_csv(csv_path, index=False)
print(f"\n✅ Saved: {csv_path}")

# ============================================================
# VISUALIZATIONS
# ============================================================
print("\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

# 1. Bar Chart Comparison
print("\n📊 Creating bar chart comparison...")
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(feature_cols))
width = 0.35

bars1 = ax.bar(x - width/2, importance_df['Whale_%'], width, 
               label='Whale Tier', color='#C73E1D', alpha=0.8)
bars2 = ax.bar(x + width/2, importance_df['Others_%'], width,
               label='Others Tier', color='#2E86AB', alpha=0.8)

ax.set_xlabel('Features', fontweight='bold', fontsize=12)
ax.set_ylabel('% Contribution to Model Decisions', fontweight='bold', fontsize=12)
ax.set_title('SHAP Feature Importance Comparison: Whale vs Others', 
             fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(importance_df['Feature'], rotation=45, ha='right')
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
bar_path = results_dir / 'feature_importance_bar_chart.png'
plt.savefig(bar_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {bar_path}")

# 2. SHAP Summary Plots (Bar) with Percentages
print("\n📊 Creating SHAP summary plots...")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Whale tier
plt.sca(axes[0])
shap.summary_plot(shap_values_whale, X_whale, 
                  plot_type="bar", show=False)
axes[0].set_title("Whale Tier: Feature Importance", fontsize=14, fontweight='bold')
axes[0].set_xlabel("Mean |SHAP value|", fontsize=12)

# Add percentage labels for Whale
whale_importance_sorted = importance_df.sort_values('Whale_Importance', ascending=True)
for i, (idx, row) in enumerate(whale_importance_sorted.iterrows()):
    # Get the bar value
    bar_value = mean_shap_whale[feature_cols.index(row['Feature'])]
    # Add percentage text at the end of each bar
    axes[0].text(bar_value, i, f"  {row['Whale_%']:.1f}%", 
                va='center', ha='left', fontweight='bold', fontsize=10)

# Others tier  
plt.sca(axes[1])
shap.summary_plot(shap_values_others, X_others_sample,
                  plot_type="bar", show=False)
axes[1].set_title("Others Tier: Feature Importance", fontsize=14, fontweight='bold')
axes[1].set_xlabel("Mean |SHAP value|", fontsize=12)

# Add percentage labels for Others
others_importance_sorted = importance_df.sort_values('Others_Importance', ascending=True)
for i, (idx, row) in enumerate(others_importance_sorted.iterrows()):
    # Get the bar value
    bar_value = mean_shap_others[feature_cols.index(row['Feature'])]
    # Add percentage text at the end of each bar
    axes[1].text(bar_value, i, f"  {row['Others_%']:.1f}%", 
                va='center', ha='left', fontweight='bold', fontsize=10)

plt.tight_layout()
summary_path = results_dir / 'shap_summary_bar_plots.png'
plt.savefig(summary_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {summary_path}")

# 3. Top 5 Features Table
print("\n📊 Creating top 5 features visualization...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Top 5 Most Important Features by Tier', 
             fontsize=16, fontweight='bold', y=1.02)

# Whale top 5
whale_top5 = importance_df.nsmallest(5, 'Whale_Rank')[['Feature', 'Whale_%', 'Whale_Rank']]
whale_top5 = whale_top5.sort_values('Whale_Rank')

axes[0].axis('tight')
axes[0].axis('off')
table1 = axes[0].table(cellText=whale_top5.values,
                       colLabels=['Feature', '% Importance', 'Rank'],
                       cellLoc='center',
                       loc='center',
                       colWidths=[0.5, 0.25, 0.25])
table1.auto_set_font_size(False)
table1.set_fontsize(11)
table1.scale(1, 2)
# Style header
for i in range(3):
    table1[(0, i)].set_facecolor('#C73E1D')
    table1[(0, i)].set_text_props(weight='bold', color='white')
axes[0].set_title('Whale Tier', fontsize=14, fontweight='bold', pad=20)

# Others top 5
others_top5 = importance_df.nsmallest(5, 'Others_Rank')[['Feature', 'Others_%', 'Others_Rank']]
others_top5 = others_top5.sort_values('Others_Rank')

axes[1].axis('tight')
axes[1].axis('off')
table2 = axes[1].table(cellText=others_top5.values,
                       colLabels=['Feature', '% Importance', 'Rank'],
                       cellLoc='center',
                       loc='center',
                       colWidths=[0.5, 0.25, 0.25])
table2.auto_set_font_size(False)
table2.set_fontsize(11)
table2.scale(1, 2)
# Style header
for i in range(3):
    table2[(0, i)].set_facecolor('#2E86AB')
    table2[(0, i)].set_text_props(weight='bold', color='white')
axes[1].set_title('Others Tier', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
table_path = results_dir / 'top5_features_table.png'
plt.savefig(table_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {table_path}")

# ============================================================
# SUMMARY REPORT
# ============================================================
print("\n" + "=" * 80)
print("GENERATING SUMMARY REPORT")
print("=" * 80)

report = []
report.append("=" * 80)
report.append("SHAP FEATURE IMPORTANCE ANALYSIS - SUMMARY REPORT")
report.append("=" * 80)
report.append("")

report.append("WHALE TIER - TOP 5 FEATURES")
report.append("-" * 80)
for idx, row in whale_top5.iterrows():
    report.append(f"{int(row['Whale_Rank'])}. {row['Feature']}: {row['Whale_%']:.2f}%")

report.append("\nOTHERS TIER - TOP 5 FEATURES")
report.append("-" * 80)
for idx, row in others_top5.iterrows():
    report.append(f"{int(row['Others_Rank'])}. {row['Feature']}: {row['Others_%']:.2f}%")

report.append("\n\nKEY DIFFERENCES BETWEEN TIERS")
report.append("-" * 80)
importance_df['Difference'] = importance_df['Whale_%'] - importance_df['Others_%']
biggest_diffs = importance_df.nlargest(3, 'Difference', keep='all')

for idx, row in biggest_diffs.iterrows():
    diff = row['Difference']
    if abs(diff) > 2:
        report.append(f"\n{row['Feature']}:")
        report.append(f"  Whale: {row['Whale_%']:.1f}% | Others: {row['Others_%']:.1f}%")
        report.append(f"  Difference: {diff:+.1f}% ({'Whale' if diff > 0 else 'Others'} customers more sensitive)")

report.append("\n\nBUSINESS INSIGHTS")
report.append("-" * 80)
whale_top1 = whale_top5.iloc[0]
others_top1 = others_top5.iloc[0]

report.append(f"\nWhale Customers:")
report.append(f"  Primary Driver: {whale_top1['Feature']} ({whale_top1['Whale_%']:.1f}%)")
report.append(f"  → Focus VIP retention programs on {whale_top1['Feature']}")

report.append(f"\nRegular Customers:")
report.append(f"  Primary Driver: {others_top1['Feature']} ({others_top1['Others_%']:.1f}%)")
report.append(f"  → Design mass-market campaigns emphasizing {others_top1['Feature']}")

report.append("\n" + "=" * 80)
report.append("END OF REPORT")
report.append("=" * 80)

# Save report
report_text = "\n".join(report)
report_path = results_dir / 'feature_importance_report.txt'
with open(report_path, 'w') as f:
    f.write(report_text)

print("\n" + report_text)

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("✅ SHAP FEATURE IMPORTANCE ANALYSIS COMPLETE")
print("=" * 80)

print(f"\n📁 Output Files:")
print(f"  1. feature_importance_comparison.csv")
print(f"  2. feature_importance_bar_chart.png")
print(f"  3. shap_summary_bar_plots.png")
print(f"  4. top5_features_table.png")
print(f"  5. feature_importance_report.txt")

print(f"\n📍 Location: {results_dir}")
print("\n✅ Analysis complete!")
