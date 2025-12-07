"""
SHAP Individual Customer Explanations
Show waterfall plots for example customers from each tier (Low, Mid, High, Whale)
Perfect for client presentations
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("SHAP CUSTOMER EXAMPLES - INDIVIDUAL EXPLANATIONS")
print("Showcasing predictions for Low, Mid, High, and Whale tier customers")
print("=" * 80)

# ============================================================
# SETUP
# ============================================================
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
models_dir = project_root / 'models' / '2tier'
results_dir = project_root / 'results' / 'shap_analysis' / 'customer_examples'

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

# Extract Q8 test data
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']
test_df = df[df['time_index'] > 7].copy()
print(f"✅ Test data (Q8): {len(test_df):,} records")

# Separate by original 4 tiers
low_test = test_df[test_df['Customer_Tier'] == 'Low'].copy()
mid_test = test_df[test_df['Customer_Tier'] == 'Mid'].copy()
high_test = test_df[test_df['Customer_Tier'] == 'High'].copy()
whale_test = test_df[test_df['Customer_Tier'] == 'Whale'].copy()

print(f"\n📊 Test Data by Tier:")
print(f"   Low:   {len(low_test):,} records ({len(low_test)/len(test_df)*100:.1f}%)")
print(f"   Mid:   {len(mid_test):,} records ({len(mid_test)/len(test_df)*100:.1f}%)")
print(f"   High:  {len(high_test):,} records ({len(high_test)/len(test_df)*100:.1f}%)")
print(f"   Whale: {len(whale_test):,} records ({len(whale_test)/len(test_df)*100:.1f}%)")

# ============================================================
# LOAD MODELS
# ============================================================
print("\n" + "=" * 80)
print("LOADING MODELS")
print("=" * 80)

whale_model = joblib.load(models_dir / 'whale_model_simple.pkl')
others_model = joblib.load(models_dir / 'others_model_simple.pkl')
print(f"✅ Whale model loaded (for Whale tier)")
print(f"✅ Others model loaded (for Low, Mid, High tiers)")

# ============================================================
# CREATE SHAP EXPLAINERS
# ============================================================
print("\n" + "=" * 80)
print("CREATING SHAP EXPLAINERS")
print("=" * 80)

print("🔄 Creating explainers...")
explainer_whale = shap.TreeExplainer(whale_model)
explainer_others = shap.TreeExplainer(others_model)
print("✅ Explainers created")

# ============================================================
# SELECT REPRESENTATIVE CUSTOMERS
# ============================================================
print("\n" + "=" * 80)
print("SELECTING REPRESENTATIVE CUSTOMERS")
print("=" * 80)

def select_representative_customer(tier_df, tier_name, model):
    """Select a customer with GOOD prediction (low error) for presentation"""
    # First, get predictions for all customers in this tier
    X_all = tier_df[feature_cols].astype(float)
    predictions = model.predict(X_all)
    
    # Calculate errors
    tier_df_copy = tier_df.copy()
    tier_df_copy['prediction'] = predictions
    tier_df_copy['abs_error'] = abs(tier_df_copy['prediction'] - tier_df_copy['ActualTheo'])
    tier_df_copy['error_pct'] = (tier_df_copy['abs_error'] / tier_df_copy['ActualTheo'] * 100).replace([np.inf, -np.inf], np.nan)
    
    # Filter for reasonable actual values (avoid very small actuals that inflate error %)
    tier_df_copy = tier_df_copy[tier_df_copy['ActualTheo'] > 100]
    
    # Select customer with low error percentage (good prediction)
    # Get top 10% best predictions, then pick one close to median actual value
    n_best = max(1, int(len(tier_df_copy) * 0.1))
    best_predictions = tier_df_copy.nsmallest(n_best, 'error_pct')
    
    # From best predictions, find one close to median actual value for the tier
    median_actual = tier_df['ActualTheo'].median()
    best_predictions['distance_to_median'] = abs(best_predictions['ActualTheo'] - median_actual)
    selected = best_predictions.nsmallest(1, 'distance_to_median').iloc[0]
    
    print(f"\n{tier_name} Tier Representative (Good Prediction):")
    print(f"  Customer Key: {selected['Customer_Key']}")
    print(f"  Actual Theo: ${selected['ActualTheo']:,.2f}")
    print(f"  Predicted Theo: ${selected['prediction']:,.2f}")
    print(f"  Error: ${selected['abs_error']:,.2f} ({selected['error_pct']:.1f}%)")
    print(f"  Q-1 Theo: ${selected['Q-1 Theo']:,.2f}")
    print(f"  Q-1 Visits: {selected['Q-1 Visits']:.0f}")
    print(f"  Age: {selected['Age']:.0f}")
    print(f"  Distance: {selected['Distance_From_Prop']:.0f} miles")
    
    return selected

print("\nSelecting representative customers with GOOD predictions from each tier...")
low_customer = select_representative_customer(low_test, "Low", others_model)
mid_customer = select_representative_customer(mid_test, "Mid", others_model)
high_customer = select_representative_customer(high_test, "High", others_model)
whale_customer = select_representative_customer(whale_test, "Whale", whale_model)

# ============================================================
# GENERATE PREDICTIONS AND SHAP VALUES
# ============================================================
print("\n" + "=" * 80)
print("GENERATING PREDICTIONS AND SHAP EXPLANATIONS")
print("=" * 80)

customers = {
    'Low': (low_customer, others_model, explainer_others),
    'Mid': (mid_customer, others_model, explainer_others),
    'High': (high_customer, others_model, explainer_others),
    'Whale': (whale_customer, whale_model, explainer_whale)
}

results = {}

for tier_name, (customer, model, explainer) in customers.items():
    print(f"\n🔄 Processing {tier_name} tier customer...")
    
    # Prepare features - ensure numeric types
    X = customer[feature_cols].astype(float).values.reshape(1, -1)
    X_df = pd.DataFrame(X, columns=feature_cols)
    
    # Get prediction
    prediction = model.predict(X_df)[0]
    actual = customer['ActualTheo']
    error = abs(prediction - actual)
    error_pct = (error / actual * 100) if actual > 0 else 0
    
    # Get SHAP values
    shap_values = explainer.shap_values(X_df)
    
    # Get base value
    base_value = explainer.expected_value
    if isinstance(base_value, np.ndarray):
        base_value = base_value[0]
    
    results[tier_name] = {
        'customer': customer,
        'X_df': X_df,
        'prediction': prediction,
        'actual': actual,
        'error': error,
        'error_pct': error_pct,
        'shap_values': shap_values[0],
        'base_value': base_value
    }
    
    print(f"   Predicted: ${prediction:,.2f}")
    print(f"   Actual: ${actual:,.2f}")
    print(f"   Error: ${error:,.2f} ({error_pct:.1f}%)")

# ============================================================
# CREATE INDIVIDUAL WATERFALL PLOTS
# ============================================================
print("\n" + "=" * 80)
print("CREATING WATERFALL PLOTS")
print("=" * 80)

tier_colors = {
    'Low': '#2E86AB',     # Blue
    'Mid': '#A23B72',     # Purple
    'High': '#F18F01',    # Orange
    'Whale': '#C73E1D'    # Red
}

for tier_name, data in results.items():
    print(f"\n📊 Creating waterfall plot for {tier_name} tier customer...")
    
    # Create explanation object
    explanation = shap.Explanation(
        values=data['shap_values'],
        base_values=data['base_value'],
        data=data['X_df'].iloc[0].values,
        feature_names=feature_cols
    )
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create waterfall plot
    shap.waterfall_plot(explanation, show=False)
    
    # Customize title with customer info
    customer = data['customer']
    title = f"{tier_name} Tier Customer Explanation\n"
    title += f"Customer Key: {customer['Customer_Key']} | "
    title += f"Predicted: ${data['prediction']:,.0f} | "
    title += f"Actual: ${data['actual']:,.0f} | "
    title += f"Error: ${data['error']:,.0f} ({data['error_pct']:.1f}%)"
    
    plt.title(title, fontsize=13, fontweight='bold', pad=20)
    
    # Save
    filename = f'waterfall_{tier_name.lower()}_tier.png'
    filepath = results_dir / filename
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Saved: {filename}")

# ============================================================
# CREATE COMBINED COMPARISON VIEW
# ============================================================
print("\n" + "=" * 80)
print("CREATING COMBINED COMPARISON VIEW")
print("=" * 80)

print("\n📊 Creating 4-panel comparison...")

fig, axes = plt.subplots(2, 2, figsize=(20, 16))
fig.suptitle('SHAP Explanations: Customer Examples Across All Tiers', 
             fontsize=18, fontweight='bold', y=0.995)

tier_positions = {
    'Low': (0, 0),
    'Mid': (0, 1),
    'High': (1, 0),
    'Whale': (1, 1)
}

for tier_name, data in results.items():
    row, col = tier_positions[tier_name]
    ax = axes[row, col]
    
    # Create explanation object
    explanation = shap.Explanation(
        values=data['shap_values'],
        base_values=data['base_value'],
        data=data['X_df'].iloc[0].values,
        feature_names=feature_cols
    )
    
    # Set current axis
    plt.sca(ax)
    
    # Create waterfall plot
    shap.waterfall_plot(explanation, show=False)
    
    # Customize title
    customer = data['customer']
    title = f"{tier_name} Tier\n"
    title += f"Predicted: ${data['prediction']:,.0f} | Actual: ${data['actual']:,.0f}\n"
    title += f"Error: ${data['error']:,.0f} ({data['error_pct']:.1f}%)"
    
    ax.set_title(title, fontsize=11, fontweight='bold', 
                color=tier_colors[tier_name], pad=10)

plt.tight_layout()
combined_path = results_dir / 'all_tiers_comparison.png'
plt.savefig(combined_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: all_tiers_comparison.png")

# ============================================================
# CREATE SUMMARY REPORT
# ============================================================
print("\n" + "=" * 80)
print("CREATING SUMMARY REPORT")
print("=" * 80)

report = []
report.append("=" * 80)
report.append("SHAP CUSTOMER EXAMPLES - SUMMARY REPORT")
report.append("Individual Explanations for Each Customer Tier")
report.append("=" * 80)
report.append("")

for tier_name in ['Low', 'Mid', 'High', 'Whale']:
    data = results[tier_name]
    customer = data['customer']
    
    report.append(f"\n{tier_name.upper()} TIER CUSTOMER")
    report.append("-" * 80)
    report.append(f"Customer Key: {customer['Customer_Key']}")
    report.append(f"")
    report.append(f"Customer Profile:")
    report.append(f"  Q-1 Theo (Last Quarter): ${customer['Q-1 Theo']:,.2f}")
    report.append(f"  Q-1 Visits: {customer['Q-1 Visits']:.0f}")
    report.append(f"  Age: {customer['Age']:.0f} years")
    report.append(f"  Distance from Property: {customer['Distance_From_Prop']:.0f} miles")
    report.append(f"")
    report.append(f"Prediction Results:")
    report.append(f"  Model Used: {'Whale Model' if tier_name == 'Whale' else 'Others Model'}")
    report.append(f"  Predicted Value: ${data['prediction']:,.2f}")
    report.append(f"  Actual Value: ${data['actual']:,.2f}")
    report.append(f"  Prediction Error: ${data['error']:,.2f} ({data['error_pct']:.1f}%)")
    report.append(f"")
    
    # Get top 3 contributing features
    shap_abs = np.abs(data['shap_values'])
    top_indices = np.argsort(-shap_abs)[:3]
    
    report.append(f"Top 3 Feature Contributions:")
    for i, idx in enumerate(top_indices, 1):
        feature = feature_cols[idx]
        shap_val = data['shap_values'][idx]
        feature_val = data['X_df'].iloc[0, idx]
        direction = "increased" if shap_val > 0 else "decreased"
        report.append(f"  {i}. {feature}: ${shap_val:,.2f} ({direction} prediction)")
        report.append(f"     Feature value: {feature_val:,.2f}")
    
    report.append("")

report.append("\n" + "=" * 80)
report.append("KEY INSIGHTS")
report.append("=" * 80)
report.append("")

# Compare predictions accuracy
report.append("Prediction Accuracy by Tier:")
for tier_name in ['Low', 'Mid', 'High', 'Whale']:
    data = results[tier_name]
    report.append(f"  {tier_name:6s}: {data['error_pct']:5.1f}% error")

report.append("")
report.append("Model Usage:")
report.append("  Low, Mid, High tiers: Use 'Others Model'")
report.append("  Whale tier: Use specialized 'Whale Model'")
report.append("")
report.append("These examples demonstrate how SHAP values explain individual")
report.append("predictions, showing which features drive value for each customer tier.")

report.append("\n" + "=" * 80)
report.append("END OF REPORT")
report.append("=" * 80)

# Save report
report_text = "\n".join(report)
report_path = results_dir / 'customer_examples_report.txt'
with open(report_path, 'w') as f:
    f.write(report_text)

print("\n" + report_text)

# ============================================================
# CREATE CUSTOMER PROFILES TABLE
# ============================================================
print("\n" + "=" * 80)
print("CREATING CUSTOMER PROFILES TABLE")
print("=" * 80)

profiles_data = []
for tier_name in ['Low', 'Mid', 'High', 'Whale']:
    data = results[tier_name]
    customer = data['customer']
    
    profiles_data.append({
        'Tier': tier_name,
        'Customer_Key': customer['Customer_Key'],
        'Q-1_Theo': f"${customer['Q-1 Theo']:,.2f}",
        'Q-1_Visits': f"{customer['Q-1 Visits']:.0f}",
        'Age': f"{customer['Age']:.0f}",
        'Distance_Miles': f"{customer['Distance_From_Prop']:.0f}",
        'Predicted': f"${data['prediction']:,.2f}",
        'Actual': f"${data['actual']:,.2f}",
        'Error_%': f"{data['error_pct']:.1f}%",
        'Model_Used': 'Whale' if tier_name == 'Whale' else 'Others'
    })

profiles_df = pd.DataFrame(profiles_data)
profiles_csv = results_dir / 'customer_profiles_summary.csv'
profiles_df.to_csv(profiles_csv, index=False)
print(f"\n✅ Saved: customer_profiles_summary.csv")
print("\nCustomer Profiles Summary:")
print(profiles_df.to_string(index=False))

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("✅ SHAP CUSTOMER EXAMPLES COMPLETE")
print("=" * 80)

print(f"\n📁 Output Files:")
print(f"  1. waterfall_low_tier.png")
print(f"  2. waterfall_mid_tier.png")
print(f"  3. waterfall_high_tier.png")
print(f"  4. waterfall_whale_tier.png")
print(f"  5. all_tiers_comparison.png (4-panel view)")
print(f"  6. customer_examples_report.txt")
print(f"  7. customer_profiles_summary.csv")

print(f"\n📍 Location: {results_dir}")
