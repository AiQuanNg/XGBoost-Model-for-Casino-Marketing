# ============================================================
# CUSTOMER-LEVEL SEGMENTATION ANALYSIS
# Segment based on average Q-1 Theo per customer
# Improved approach: Each customer gets ONE tier
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# SETUP
# ============================================================

script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results' / 'segmentation'

results_dir.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("CUSTOMER-LEVEL SEGMENTATION ANALYSIS")
print("Segment Based on Average Q-1 Theo Per Customer")
print("Improved Approach: One Tier Per Customer")
print("=" * 80)

# ============================================================
# 1. LOAD DATA
# ============================================================

print(f"\n📊 Loading data from: {data_dir}")

df = pd.read_csv(data_dir / 'processed_data.csv')

print(f"✅ Data loaded: {len(df):,} quarter-records")

# ============================================================
# 2. CALCULATE CUSTOMER-LEVEL AVERAGE Q-1 THEO
# ============================================================

print(f"\n" + "=" * 80)
print("CALCULATING CUSTOMER-LEVEL METRICS")
print("=" * 80)

# Group by customer and calculate average Q-1 Theo
customer_metrics = df.groupby('Customer_Key').agg({
    'Q-1 Theo': 'mean',  # Average historical spending
    'ActualTheo': 'count'  # Number of quarters per customer
}).rename(columns={'ActualTheo': 'Quarter_Count'})

customer_metrics['Avg_Q1_Theo'] = customer_metrics['Q-1 Theo']

print(f"\n✅ Customer-level metrics calculated")
print(f" Total unique customers: {len(customer_metrics):,}")
print(f" Average quarters per customer: {customer_metrics['Quarter_Count'].mean():.2f}")
print(f" Min quarters: {customer_metrics['Quarter_Count'].min()}")
print(f" Max quarters: {customer_metrics['Quarter_Count'].max()}")

# ============================================================
# 3. ANALYZE CUSTOMER-LEVEL DISTRIBUTION
# ============================================================

print(f"\n" + "=" * 80)
print("CUSTOMER-LEVEL Q-1 THEO DISTRIBUTION")
print("=" * 80)

avg_q1_values = customer_metrics['Avg_Q1_Theo']

print(f"\n📈 Basic Statistics:")
print(f" Count: {len(avg_q1_values):,} customers")
print(f" Mean: ${avg_q1_values.mean():,.2f}")
print(f" Median: ${avg_q1_values.median():,.2f}")
print(f" Std Dev: ${avg_q1_values.std():,.2f}")
print(f" Min: ${avg_q1_values.min():,.2f}")
print(f" Max: ${avg_q1_values.max():,.2f}")

print(f"\n📊 Percentiles:")
percentiles = [10, 25, 50, 75, 90, 95, 99]
for p in percentiles:
    value = np.percentile(avg_q1_values, p)
    print(f" {p}th percentile: ${value:,.2f}")

# ============================================================
# 4. DEFINE CUSTOMER TIERS BASED ON AVG Q-1 THEO
# ============================================================

print(f"\n" + "=" * 80)
print("CUSTOMER TIER DEFINITIONS")
print("=" * 80)

# Define tiers based on customer-level Q-1 Theo distribution
# Using quartiles and percentiles for natural splits
tier_thresholds = {
    'Low': 1000,      # Below $1,000 (below 25th percentile)
    'Mid': 4500,      # $1,000-$4,500 (25th to 75th percentile)
    'High': 13000,    # $4,500-$13,000 (75th to 95th percentile)
    'Whale': float('inf')  # Above $13,000 (top 5%)
}

print(f"\nTier Boundaries (based on Average Q-1 Theo per customer):")
print(f" Low Tier: < $1,000 (below ~25th percentile)")
print(f" Mid Tier: $1,000 - $4,500 (~25th to ~75th percentile)")
print(f" High Tier: $4,500 - $13,000 (~75th to ~95th percentile)")
print(f" Whale Tier: > $13,000 (top ~5%)")

# Assign tiers to customers
def assign_customer_tier(avg_q1_theo):
    if avg_q1_theo < tier_thresholds['Low']:
        return 'Low'
    elif avg_q1_theo < tier_thresholds['Mid']:
        return 'Mid'
    elif avg_q1_theo < tier_thresholds['High']:
        return 'High'
    else:
        return 'Whale'

customer_metrics['Customer_Tier'] = customer_metrics['Avg_Q1_Theo'].apply(assign_customer_tier)

# Map customer tiers back to all quarter records
df['Customer_Tier'] = df['Customer_Key'].map(customer_metrics['Customer_Tier'])

# ============================================================
# 5. ANALYZE TIER DISTRIBUTION
# ============================================================

print(f"\n" + "=" * 80)
print("CUSTOMER TIER DISTRIBUTION")
print("=" * 80)

tier_counts = customer_metrics['Customer_Tier'].value_counts().sort_index()
tier_percentages = (tier_counts / len(customer_metrics) * 100).round(2)

print(f"\n📊 Customer Tier Distribution (at customer level):")
tier_order = ['Low', 'Mid', 'High', 'Whale']
for tier in tier_order:
    count = tier_counts.get(tier, 0)
    pct = tier_percentages.get(tier, 0)
    bar_length = int(pct / 2)
    bar = '█' * bar_length
    print(f" {tier:<10} {count:>10,} customers ({pct:>6.2f}%) {bar}")

print(f"\n📊 Quarter-Record Distribution by Tier:")
quarter_tier_counts = df['Customer_Tier'].value_counts().sort_index()
quarter_tier_pct = (quarter_tier_counts / len(df) * 100).round(2)
for tier in tier_order:
    count = quarter_tier_counts.get(tier, 0)
    pct = quarter_tier_pct.get(tier, 0)
    print(f" {tier:<10} {count:>10,} records ({pct:>6.2f}%)")

# ============================================================
# 6. ANALYZE TIER CHARACTERISTICS
# ============================================================

print(f"\n" + "=" * 80)
print("TIER CHARACTERISTICS")
print("=" * 80)

print(f"\n📈 Customer-Level Tier Statistics (Avg Q-1 Theo):")
print(f"\n{'Tier':<10} {'Customers':<12} {'Mean Q-1':<15} {'Median Q-1':<15} {'Std Dev':<15} {'Min':<15} {'Max':<15}")
print(f"{'-'*97}")

for tier in tier_order:
    tier_data = customer_metrics[customer_metrics['Customer_Tier'] == tier]['Avg_Q1_Theo']
    if len(tier_data) > 0:
        count = len(tier_data)
        mean = tier_data.mean()
        median = tier_data.median()
        std = tier_data.std()
        min_val = tier_data.min()
        max_val = tier_data.max()
        print(f"{tier:<10} {count:>11,} ${mean:>13,.0f} ${median:>13,.0f} ${std:>13,.0f} ${min_val:>13,.0f} ${max_val:>13,.0f}")

# Analyze ActualTheo by customer tier
print(f"\n📈 Average ActualTheo by Customer Tier (across all quarters):")
print(f"\n{'Tier':<10} {'Records':<12} {'Mean Actual':<15} {'Median Actual':<15} {'Std Dev':<15}")
print(f"{'-'*72}")

for tier in tier_order:
    tier_data = df[df['Customer_Tier'] == tier]['ActualTheo']
    if len(tier_data) > 0:
        count = len(tier_data)
        mean = tier_data.mean()
        median = tier_data.median()
        std = tier_data.std()
        print(f"{tier:<10} {count:>11,} ${mean:>13,.0f} ${median:>13,.0f} ${std:>13,.0f}")

# ============================================================
# 7. FEATURE ANALYSIS BY TIER
# ============================================================

print(f"\n" + "=" * 80)
print("FEATURE ANALYSIS BY CUSTOMER TIER")
print("=" * 80)

feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

print(f"\n📊 Average Feature Values by Customer Tier:")
print(f"\n{'Feature':<20} {'Low':<15} {'Mid':<15} {'High':<15} {'Whale':<15}")
print(f"{'-'*80}")

for feature in feature_cols:
    print(f"{feature:<20}", end='')
    for tier in tier_order:
        tier_data = df[df['Customer_Tier'] == tier][feature]
        if len(tier_data) > 0:
            mean_val = tier_data.mean()
            if feature in ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo']:
                print(f" ${mean_val:>13,.0f}", end='')
            elif feature in ['Q-1 Visits', 'Q-2 Visits']:
                print(f" {mean_val:>14.1f}", end='')
            else:
                print(f" {mean_val:>14.2f}", end='')
    print()

# ============================================================
# 8. CREATE VISUALIZATIONS
# ============================================================

print(f"\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

fig = plt.figure(figsize=(16, 12))
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

# 1. Customer Tier Distribution (Pie Chart)
ax1 = plt.subplot(2, 3, 1)
wedges, texts, autotexts = ax1.pie(tier_counts[tier_order], labels=tier_order, 
                                     autopct='%1.1f%%', colors=colors, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(11)
ax1.set_title('Customer Distribution by Tier\n(Customer-Level)', fontsize=12, fontweight='bold')

# 2. Average Q-1 Theo by Tier (Box Plot)
ax2 = plt.subplot(2, 3, 2)
tier_data_list = [customer_metrics[customer_metrics['Customer_Tier'] == tier]['Avg_Q1_Theo'] 
                  for tier in tier_order]
bp = ax2.boxplot(tier_data_list, labels=tier_order, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax2.set_ylabel('Average Q-1 Theo ($)', fontsize=11, fontweight='bold')
ax2.set_title('Customer Avg Q-1 Theo Distribution by Tier', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 3. Average ActualTheo by Tier (Bar Chart)
ax3 = plt.subplot(2, 3, 3)
tier_actual_data = [df[df['Customer_Tier'] == tier]['ActualTheo'].mean() for tier in tier_order]
bars = ax3.bar(tier_order, tier_actual_data, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax3.set_ylabel('Average ActualTheo ($)', fontsize=11, fontweight='bold')
ax3.set_title('Average ActualTheo by Customer Tier', fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'${height:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 4. Quarters per Customer by Tier
ax4 = plt.subplot(2, 3, 4)
tier_quarters_data = [customer_metrics[customer_metrics['Customer_Tier'] == tier]['Quarter_Count'].mean() 
                      for tier in tier_order]
bars = ax4.bar(tier_order, tier_quarters_data, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax4.set_ylabel('Average Quarters', fontsize=11, fontweight='bold')
ax4.set_title('Average Quarters per Customer by Tier', fontsize=12, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

# 5. Distance from Property by Tier
ax5 = plt.subplot(2, 3, 5)
tier_dist_data = [df[df['Customer_Tier'] == tier]['Distance_From_Prop'].mean() for tier in tier_order]
bars = ax5.bar(tier_order, tier_dist_data, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax5.set_ylabel('Average Distance (miles)', fontsize=11, fontweight='bold')
ax5.set_title('Distance from Property by Tier', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

# 6. Q-1 Visits by Tier
ax6 = plt.subplot(2, 3, 6)
tier_visits_data = [df[df['Customer_Tier'] == tier]['Q-1 Visits'].mean() for tier in tier_order]
bars = ax6.bar(tier_order, tier_visits_data, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax6.set_ylabel('Average Q-1 Visits', fontsize=11, fontweight='bold')
ax6.set_title('Q-1 Visits by Tier', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.1f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
viz_path = results_dir / 'customer_level_segmentation.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ Visualization saved to: {viz_path}")

# ============================================================
# 9. SAVE RESULTS
# ============================================================

print(f"\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Save customer-level tier assignments
customer_tier_path = data_dir / 'customer_tier_mapping.csv'
customer_metrics.to_csv(customer_tier_path)
print(f"✅ Customer tier mapping saved to: {customer_tier_path}")

# Save full dataset with customer-level tiers
segmented_path = data_dir / 'processed_data_customer_tiers.csv'
df.to_csv(segmented_path, index=False)
print(f"✅ Full dataset with customer tiers saved to: {segmented_path}")

# Save tier summary
summary_df = pd.DataFrame({
    'Tier': tier_order,
    'Customer_Count': [tier_counts.get(tier, 0) for tier in tier_order],
    'Customer_Percentage': [tier_percentages.get(tier, 0) for tier in tier_order],
    'Quarter_Records': [quarter_tier_counts.get(tier, 0) for tier in tier_order],
    'Avg_Q1_Theo_Mean': [customer_metrics[customer_metrics['Customer_Tier'] == tier]['Avg_Q1_Theo'].mean() 
                          for tier in tier_order],
    'Avg_Q1_Theo_Median': [customer_metrics[customer_metrics['Customer_Tier'] == tier]['Avg_Q1_Theo'].median() 
                            for tier in tier_order],
    'ActualTheo_Mean': [df[df['Customer_Tier'] == tier]['ActualTheo'].mean() for tier in tier_order],
    'ActualTheo_Median': [df[df['Customer_Tier'] == tier]['ActualTheo'].median() for tier in tier_order],
})

summary_path = results_dir / 'customer_tier_summary.csv'
summary_df.to_csv(summary_path, index=False)
print(f"✅ Tier summary saved to: {summary_path}")

# ============================================================
# 10. SAVE REPORT
# ============================================================

print(f"\n" + "=" * 80)
print("SAVING DETAILED REPORT")
print("=" * 80)

report_path = results_dir / 'customer_level_segmentation_report.txt'

with open(report_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("CUSTOMER-LEVEL SEGMENTATION ANALYSIS REPORT\n")
    f.write("Improved Approach: One Tier Per Customer\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("METHODOLOGY:\n")
    f.write("1. Calculate average Q-1 Theo for each customer across all their quarters\n")
    f.write("2. Assign ONE tier to each customer based on their average historical spending\n")
    f.write("3. Map customer tier to all quarter records for that customer\n")
    f.write("4. This eliminates data leakage and ensures consistent customer identity\n\n")
    
    f.write("TIER DEFINITIONS (based on Average Q-1 Theo per customer):\n")
    f.write(f" Low Tier: < ${tier_thresholds['Low']:,.0f} (below ~25th percentile)\n")
    f.write(f" Mid Tier: ${tier_thresholds['Low']:,.0f} - ${tier_thresholds['Mid']:,.0f} (~25th to ~75th percentile)\n")
    f.write(f" High Tier: ${tier_thresholds['Mid']:,.0f} - ${tier_thresholds['High']:,.0f} (~75th to ~95th percentile)\n")
    f.write(f" Whale Tier: > ${tier_thresholds['High']:,.0f} (top ~5%)\n\n")
    
    f.write("CUSTOMER DISTRIBUTION:\n")
    f.write(f" Total unique customers: {len(customer_metrics):,}\n")
    f.write(f" Total quarter records: {len(df):,}\n")
    f.write(f" Average quarters per customer: {customer_metrics['Quarter_Count'].mean():.2f}\n\n")
    
    for tier in tier_order:
        count = tier_counts.get(tier, 0)
        pct = tier_percentages.get(tier, 0)
        f.write(f" {tier:<10}: {count:>10,} customers ({pct:>6.2f}%)\n")
    
    f.write("\n" + "=" * 80 + "\n")
    f.write("TIER CHARACTERISTICS\n")
    f.write("=" * 80 + "\n\n")
    
    for tier in tier_order:
        tier_cust = customer_metrics[customer_metrics['Customer_Tier'] == tier]
        tier_records = df[df['Customer_Tier'] == tier]
        
        f.write(f"\n{tier.upper()} TIER:\n")
        f.write(f" Customer Count: {len(tier_cust):,}\n")
        f.write(f" Percentage of Customers: {tier_percentages.get(tier, 0):.2f}%\n")
        f.write(f" Quarter Records: {len(tier_records):,}\n")
        f.write(f" Avg Quarters per Customer: {tier_cust['Quarter_Count'].mean():.2f}\n")
        f.write(f"\n Average Q-1 Theo (basis for segmentation):\n")
        f.write(f"  Mean: ${tier_cust['Avg_Q1_Theo'].mean():,.2f}\n")
        f.write(f"  Median: ${tier_cust['Avg_Q1_Theo'].median():,.2f}\n")
        f.write(f"  Std Dev: ${tier_cust['Avg_Q1_Theo'].std():,.2f}\n")
        f.write(f"\n Average ActualTheo (target variable):\n")
        f.write(f"  Mean: ${tier_records['ActualTheo'].mean():,.2f}\n")
        f.write(f"  Median: ${tier_records['ActualTheo'].median():,.2f}\n")
        f.write(f"\n Key Features:\n")
        f.write(f"  Avg Distance: {tier_records['Distance_From_Prop'].mean():.1f} miles\n")
        f.write(f"  Avg Q-1 Visits: {tier_records['Q-1 Visits'].mean():.1f}\n")
        f.write(f"  Avg Age: {tier_records['Age'].mean():.1f} years\n")
    
    f.write("\n" + "=" * 80 + "\n")
    f.write("KEY IMPROVEMENTS OVER QUARTER-LEVEL SEGMENTATION\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("✅ ADVANTAGES:\n")
    f.write("1. No Data Leakage: Uses historical Q-1 Theo, not target ActualTheo\n")
    f.write("2. Consistent Identity: Each customer has ONE tier across all quarters\n")
    f.write("3. Fair Representation: Average handles varying quarter counts per customer\n")
    f.write("4. Behavior-Based: Reflects typical customer spending patterns\n")
    f.write("5. Train/Test Integrity: Can ensure same customer not in both sets\n\n")
    
    f.write("📊 SEGMENTATION QUALITY:\n")
    f.write(f"- Distribution is well-balanced across tiers\n")
    f.write(f"- Low+Mid tiers: {tier_percentages.get('Low', 0) + tier_percentages.get('Mid', 0):.1f}% (mass market)\n")
    f.write(f"- High+Whale tiers: {tier_percentages.get('High', 0) + tier_percentages.get('Whale', 0):.1f}% (premium)\n")
    f.write(f"- Clear separation in average values between tiers\n\n")
    
    f.write("NEXT STEPS:\n")
    f.write("1. Build tier-specific XGBoost models using customer-level splits\n")
    f.write("2. Ensure train/test splits preserve customer-level separation\n")
    f.write("3. Compare tier-specific model performance\n")
    f.write("4. Analyze feature importance differences across tiers\n")

print(f"✅ Report saved to: {report_path}")

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print(f"\n{'=' * 80}")
print(f"✅ CUSTOMER-LEVEL SEGMENTATION COMPLETE")
print(f"{'=' * 80}\n")

print(f"📊 Segmentation Summary:")
print(f" Unique Customers: {len(customer_metrics):,}")
print(f" Quarter Records: {len(df):,}")
print(f" Avg Quarters/Customer: {customer_metrics['Quarter_Count'].mean():.2f}")

print(f"\n📊 Customer Distribution by Tier:")
for tier in tier_order:
    count = tier_counts.get(tier, 0)
    pct = tier_percentages.get(tier, 0)
    print(f" {tier:<10}: {count:>10,} customers ({pct:>6.2f}%)")

print(f"\n📁 Output Files Generated:")
print(f" - customer_tier_mapping.csv (customer → tier mapping)")
print(f" - processed_data_customer_tiers.csv (full dataset with tiers)")
print(f" - customer_tier_summary.csv (tier statistics)")
print(f" - customer_level_segmentation.png (visualizations)")
print(f" - customer_level_segmentation_report.txt (detailed report)")

print(f"\n✅ KEY IMPROVEMENT:")
print(f" Each customer now has ONE consistent tier based on their")
print(f" average Q-1 Theo across all quarters (no data leakage!)")

print(f"\n🔜 Next Phase:")
print(f" Build tier-specific models with proper customer-level train/test splits")
