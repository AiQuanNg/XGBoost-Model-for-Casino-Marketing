"""
SHAP Beeswarm & Dependence Plots
Show feature value impacts and relationships - Great for client presentations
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
print("SHAP BEESWARM & DEPENDENCE PLOTS")
print("Advanced Feature Impact Visualizations for Client Presentations")
print("=" * 80)

# ============================================================
# SETUP
# ============================================================
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
models_dir = project_root / 'models' / '2tier'
results_dir = project_root / 'results' / 'shap_analysis' / 'advanced_plots'

results_dir.mkdir(parents=True, exist_ok=True)
print(f"\n📁 Results will be saved to: {results_dir}")

# ============================================================
# LOAD DATA
# ============================================================
print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

df = pd.read_csv(data_dir / 'processed_data_customer_tiers.csv')
feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']
test_df = df[df['time_index'] > 7].copy()

test_df['Tier_2'] = test_df['Customer_Tier'].apply(lambda x: 'Whale' if x == 'Whale' else 'Others')
whale_test = test_df[test_df['Tier_2'] == 'Whale']
others_test = test_df[test_df['Tier_2'] == 'Others']

print(f"✅ Data loaded: Whale ({len(whale_test):,}), Others ({len(others_test):,})")

X_whale = whale_test[feature_cols]
X_others = others_test[feature_cols].sample(n=min(5000, len(others_test)), random_state=42)

# ============================================================
# LOAD MODELS & CREATE EXPLAINERS
# ============================================================
print("\n" + "=" * 80)
print("LOADING MODELS")
print("=" * 80)

whale_model = joblib.load(models_dir / 'whale_model_simple.pkl')
others_model = joblib.load(models_dir / 'others_model_simple.pkl')
print("✅ Models loaded")

explainer_whale = shap.TreeExplainer(whale_model)
explainer_others = shap.TreeExplainer(others_model)
print("✅ SHAP explainers created")

# ============================================================
# CALCULATE SHAP VALUES
# ============================================================
print("\n" + "=" * 80)
print("CALCULATING SHAP VALUES")
print("=" * 80)

print(f"🔄 Computing SHAP values for Whale tier ({len(X_whale):,} samples)...")
shap_values_whale = explainer_whale.shap_values(X_whale)
print("✅ Whale SHAP values computed")

print(f"🔄 Computing SHAP values for Others tier ({len(X_others):,} samples)...")
shap_values_others = explainer_others.shap_values(X_others)
print("✅ Others SHAP values computed")

# ============================================================
# 1. BEESWARM PLOTS (Show Feature Value Impact)
# ============================================================
print("\n" + "=" * 80)
print("CREATING BEESWARM PLOTS")
print("=" * 80)
print("\n💡 Beeswarm plots show:")
print("   - Each dot = one customer")
print("   - Horizontal position = impact on prediction")
print("   - Color = feature value (red=high, blue=low)")

fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Whale tier
plt.sca(axes[0])
shap.summary_plot(shap_values_whale, X_whale, show=False, plot_size=None)
axes[0].set_title("Whale Tier: How Feature Values Impact Predictions", 
                 fontsize=14, fontweight='bold')
axes[0].set_xlabel("SHAP value (impact on prediction)", fontsize=12)

# Others tier
plt.sca(axes[1])
shap.summary_plot(shap_values_others, X_others, show=False, plot_size=None)
axes[1].set_title("Others Tier: How Feature Values Impact Predictions", 
                 fontsize=14, fontweight='bold')
axes[1].set_xlabel("SHAP value (impact on prediction)", fontsize=12)

plt.tight_layout()
beeswarm_path = results_dir / 'beeswarm_plots.png'
plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✅ Saved: beeswarm_plots.png")

# ============================================================
# 2. DEPENDENCE PLOTS (Show Relationships)
# ============================================================
print("\n" + "=" * 80)
print("CREATING DEPENDENCE PLOTS")
print("=" * 80)
print("\n💡 Dependence plots show:")
print("   - How each feature's value affects predictions")
print("   - Non-linear relationships")
print("   - Interaction effects with other features")

# Get top 3 features for each tier
mean_shap_whale = np.abs(shap_values_whale).mean(axis=0)
mean_shap_others = np.abs(shap_values_others).mean(axis=0)

top_whale_indices = np.argsort(-mean_shap_whale)[:3]
top_others_indices = np.argsort(-mean_shap_others)[:3]

# Whale tier dependence plots
print("\n📊 Creating Whale tier dependence plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Whale Tier: Feature Dependence Plots', fontsize=16, fontweight='bold')

for i, idx in enumerate(top_whale_indices):
    plt.sca(axes[i])
    feature_name = feature_cols[idx]
    shap.dependence_plot(idx, shap_values_whale, X_whale, 
                        show=False, ax=axes[i])
    axes[i].set_title(f"{feature_name} Impact", fontweight='bold', fontsize=12)
    axes[i].set_ylabel("SHAP value (impact on prediction)", fontsize=10)

plt.tight_layout()
whale_dep_path = results_dir / 'dependence_whale_top3.png'
plt.savefig(whale_dep_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: dependence_whale_top3.png")

# Others tier dependence plots
print("📊 Creating Others tier dependence plots...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Others Tier: Feature Dependence Plots', fontsize=16, fontweight='bold')

for i, idx in enumerate(top_others_indices):
    plt.sca(axes[i])
    feature_name = feature_cols[idx]
    shap.dependence_plot(idx, shap_values_others, X_others,
                        show=False, ax=axes[i])
    axes[i].set_title(f"{feature_name} Impact", fontweight='bold', fontsize=12)
    axes[i].set_ylabel("SHAP value (impact on prediction)", fontsize=10)

plt.tight_layout()
others_dep_path = results_dir / 'dependence_others_top3.png'
plt.savefig(others_dep_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: dependence_others_top3.png")

# ============================================================
# 3. FORCE PLOTS (Interactive-style, saved as static)
# ============================================================
print("\n" + "=" * 80)
print("CREATING FORCE PLOTS")
print("=" * 80)
print("\n💡 Force plots show:")
print("   - Base value (average prediction)")
print("   - Forces pushing prediction higher (red)")
print("   - Forces pushing prediction lower (blue)")

# Select a few representative customers
whale_samples = [0, len(X_whale)//2, len(X_whale)-1]
others_samples = [0, len(X_others)//2, len(X_others)-1]

# Whale force plot
print("\n📊 Creating Whale tier force plots...")
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('Whale Tier: Force Plots (Individual Predictions)', 
             fontsize=14, fontweight='bold')

base_val = explainer_whale.expected_value
if isinstance(base_val, np.ndarray):
    base_val = base_val[0]

for i, sample_idx in enumerate(whale_samples):
    ax = axes[i]
    
    # Create force plot
    shap_val = shap_values_whale[sample_idx]
    feature_vals = X_whale.iloc[sample_idx].values
    prediction = whale_model.predict(X_whale.iloc[[sample_idx]])[0]
    
    # Manual force plot visualization
    ax.barh(range(len(feature_cols)), shap_val, 
           color=['#FF0D57' if v > 0 else '#1E88E5' for v in shap_val])
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(feature_cols)))
    ax.set_yticklabels([f"{feature_cols[j]}\n{feature_vals[j]:.1f}" for j in range(len(feature_cols))],
                       fontsize=9)
    ax.set_xlabel('SHAP value (impact on prediction)', fontsize=10)
    ax.set_title(f'Sample {i+1}: Prediction = ${prediction:,.0f} | Base = ${base_val:,.0f}',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
whale_force_path = results_dir / 'force_plots_whale.png'
plt.savefig(whale_force_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: force_plots_whale.png")

# Others force plot
print("📊 Creating Others tier force plots...")
fig, axes = plt.subplots(3, 1, figsize=(14, 10))
fig.suptitle('Others Tier: Force Plots (Individual Predictions)', 
             fontsize=14, fontweight='bold')

base_val_others = explainer_others.expected_value
if isinstance(base_val_others, np.ndarray):
    base_val_others = base_val_others[0]

for i, sample_idx in enumerate(others_samples):
    ax = axes[i]
    
    shap_val = shap_values_others[sample_idx]
    feature_vals = X_others.iloc[sample_idx].values
    prediction = others_model.predict(X_others.iloc[[sample_idx]])[0]
    
    ax.barh(range(len(feature_cols)), shap_val,
           color=['#FF0D57' if v > 0 else '#1E88E5' for v in shap_val])
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(feature_cols)))
    ax.set_yticklabels([f"{feature_cols[j]}\n{feature_vals[j]:.1f}" for j in range(len(feature_cols))],
                       fontsize=9)
    ax.set_xlabel('SHAP value (impact on prediction)', fontsize=10)
    ax.set_title(f'Sample {i+1}: Prediction = ${prediction:,.0f} | Base = ${base_val_others:,.0f}',
                fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
others_force_path = results_dir / 'force_plots_others.png'
plt.savefig(others_force_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: force_plots_others.png")

# ============================================================
# 4. DECISION PLOT (Show prediction paths)
# ============================================================
print("\n" + "=" * 80)
print("CREATING DECISION PLOTS")
print("=" * 80)
print("\n💡 Decision plots show:")
print("   - How each feature sequentially changes the prediction")
print("   - The path from base value to final prediction")

# Whale decision plot
print("\n📊 Creating Whale tier decision plot...")
sample_indices = np.random.choice(len(X_whale), min(100, len(X_whale)), replace=False)

plt.figure(figsize=(12, 8))
shap.decision_plot(base_val, shap_values_whale[sample_indices], 
                   X_whale.iloc[sample_indices],
                   feature_names=feature_cols,
                   show=False)
plt.title('Whale Tier: Decision Plot (100 customers)', fontsize=14, fontweight='bold')
plt.tight_layout()
whale_decision_path = results_dir / 'decision_plot_whale.png'
plt.savefig(whale_decision_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: decision_plot_whale.png")

# Others decision plot
print("📊 Creating Others tier decision plot...")
sample_indices = np.random.choice(len(X_others), min(100, len(X_others)), replace=False)

plt.figure(figsize=(12, 8))
shap.decision_plot(base_val_others, shap_values_others[sample_indices],
                   X_others.iloc[sample_indices],
                   feature_names=feature_cols,
                   show=False)
plt.title('Others Tier: Decision Plot (100 customers)', fontsize=14, fontweight='bold')
plt.tight_layout()
others_decision_path = results_dir / 'decision_plot_others.png'
plt.savefig(others_decision_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: decision_plot_others.png")
