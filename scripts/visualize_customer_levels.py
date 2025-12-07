"""
Customer Level Visualization Dashboard
Create comprehensive charts showing all customer tier characteristics
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("CUSTOMER LEVEL VISUALIZATION DASHBOARD")
print("Comprehensive Charts for All Customer Tiers")
print("=" * 80)

# ============================================================
# SETUP
# ============================================================
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results' / 'customer_level_charts'

results_dir.mkdir(parents=True, exist_ok=True)
print(f"\n📁 Charts will be saved to: {results_dir}")

# ============================================================
# LOAD DATA
# ============================================================
print("\n" + "=" * 80)
print("LOADING DATA")
print("=" * 80)

df = pd.read_csv(data_dir / 'processed_data_customer_tiers.csv')
customer_mapping = pd.read_csv(data_dir / 'customer_tier_mapping.csv')

print(f"✅ Data loaded: {len(df):,} records, {len(customer_mapping):,} customers")

tier_order = ['Low', 'Mid', 'High', 'Whale']
tier_colors = {
    'Low': '#2E86AB',
    'Mid': '#A23B72', 
    'High': '#F18F01',
    'Whale': '#C73E1D'
}

# ============================================================
# CHART 1: CUSTOMER DISTRIBUTION OVERVIEW
# ============================================================
print("\n" + "=" * 80)
print("CHART 1: CUSTOMER DISTRIBUTION OVERVIEW")
print("=" * 80)

fig = plt.figure(figsize=(20, 5))

# Count customers per tier
tier_counts = customer_mapping['Customer_Tier'].value_counts()[tier_order]
tier_pct = (tier_counts / len(customer_mapping) * 100)

# 1a. Pie Chart
ax1 = plt.subplot(1, 4, 1)
colors = [tier_colors[tier] for tier in tier_order]
wedges, texts, autotexts = ax1.pie(tier_counts, labels=tier_order, autopct='%1.1f%%',
                                     colors=colors, startangle=90, textprops={'fontsize': 11})
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
ax1.set_title('Customer Distribution\nby Tier', fontsize=13, fontweight='bold')

# 1b. Bar Chart with counts
ax2 = plt.subplot(1, 4, 2)
bars = ax2.bar(tier_order, tier_counts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Number of Customers', fontsize=11, fontweight='bold')
ax2.set_title('Customer Count by Tier', fontsize=13, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)
for bar, count in zip(bars, tier_counts):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(count):,}\n({count/len(customer_mapping)*100:.1f}%)',
            ha='center', va='bottom', fontweight='bold', fontsize=9)

# 1c. Cumulative percentage
ax3 = plt.subplot(1, 4, 3)
cumulative_pct = tier_pct.cumsum()
ax3.plot(tier_order, cumulative_pct, marker='o', linewidth=3, markersize=10, color='#2E86AB')
ax3.fill_between(range(len(tier_order)), cumulative_pct, alpha=0.3, color='#2E86AB')
ax3.set_ylabel('Cumulative %', fontsize=11, fontweight='bold')
ax3.set_title('Cumulative Customer Distribution', fontsize=13, fontweight='bold')
ax3.grid(True, alpha=0.3)
for i, (tier, pct) in enumerate(zip(tier_order, cumulative_pct)):
    ax3.text(i, pct + 2, f'{pct:.1f}%', ha='center', fontweight='bold', fontsize=10)

# 1d. Value distribution (ActualTheo)
ax4 = plt.subplot(1, 4, 4)
tier_value_totals = []
for tier in tier_order:
    total_value = df[df['Customer_Tier'] == tier]['ActualTheo'].sum()
    tier_value_totals.append(total_value)
tier_value_pct = np.array(tier_value_totals) / sum(tier_value_totals) * 100
bars = ax4.bar(tier_order, tier_value_pct, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax4.set_ylabel('% of Total Value', fontsize=11, fontweight='bold')
ax4.set_title('Revenue Distribution by Tier', fontsize=13, fontweight='bold')
ax4.grid(axis='y', alpha=0.3)
for bar, pct in zip(bars, tier_value_pct):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
            f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
chart1_path = results_dir / 'chart1_customer_distribution.png'
plt.savefig(chart1_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {chart1_path.name}")

# ============================================================
# CHART 2: SPENDING CHARACTERISTICS
# ============================================================
print("\n" + "=" * 80)
print("CHART 2: SPENDING CHARACTERISTICS")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Customer Tier Spending Characteristics', fontsize=16, fontweight='bold')

# 2a. Average Q-1 Theo (segmentation basis)
ax = axes[0, 0]
avg_q1_theo = [customer_mapping[customer_mapping['Customer_Tier'] == tier]['Avg_Q1_Theo'].mean() 
               for tier in tier_order]
bars = ax.bar(tier_order, avg_q1_theo, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average Q-1 Theo ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Q-1 Theo by Tier\n(Segmentation Basis)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, avg_q1_theo):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 2b. Average ActualTheo (target variable)
ax = axes[0, 1]
avg_actual = [df[df['Customer_Tier'] == tier]['ActualTheo'].mean() for tier in tier_order]
bars = ax.bar(tier_order, avg_actual, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average ActualTheo ($)', fontsize=11, fontweight='bold')
ax.set_title('Average ActualTheo by Tier\n(Target Variable)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, avg_actual):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 2c. Median ActualTheo
ax = axes[0, 2]
median_actual = [df[df['Customer_Tier'] == tier]['ActualTheo'].median() for tier in tier_order]
bars = ax.bar(tier_order, median_actual, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Median ActualTheo ($)', fontsize=11, fontweight='bold')
ax.set_title('Median ActualTheo by Tier\n(Less affected by outliers)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, median_actual):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 2d. Box plot of ActualTheo distribution
ax = axes[1, 0]
tier_data_list = [df[df['Customer_Tier'] == tier]['ActualTheo'] for tier in tier_order]
bp = ax.boxplot(tier_data_list, labels=tier_order, patch_artist=True, showfliers=False)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('ActualTheo ($)', fontsize=11, fontweight='bold')
ax.set_title('ActualTheo Distribution by Tier\n(Box Plot, outliers hidden)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 2e. Q-2 and Q-3 Theo comparison
ax = axes[1, 1]
x = np.arange(len(tier_order))
width = 0.35
q2_theo = [df[df['Customer_Tier'] == tier]['Q-2 Theo'].mean() for tier in tier_order]
q3_theo = [df[df['Customer_Tier'] == tier]['Q-3 Theo'].mean() for tier in tier_order]
bars1 = ax.bar(x - width/2, q2_theo, width, label='Q-2 Theo', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, q3_theo, width, label='Q-3 Theo', alpha=0.8, edgecolor='black')
ax.set_ylabel('Average Theo ($)', fontsize=11, fontweight='bold')
ax.set_title('Historical Spending (Q-2 & Q-3)\nby Tier', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(tier_order)
ax.legend()
ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))

# 2f. Value concentration
ax = axes[1, 2]
tier_total_values = [df[df['Customer_Tier'] == tier]['ActualTheo'].sum() for tier in tier_order]
total_value = sum(tier_total_values)
tier_value_pct = [v/total_value*100 for v in tier_total_values]
cumulative_value = np.cumsum(tier_value_pct[::-1])[::-1]
bars = ax.bar(tier_order, tier_value_pct, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('% of Total Revenue', fontsize=11, fontweight='bold')
ax.set_title('Revenue Concentration by Tier\n(Top tiers generate most value)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, pct in zip(bars, tier_value_pct):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
chart2_path = results_dir / 'chart2_spending_characteristics.png'
plt.savefig(chart2_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {chart2_path.name}")

# ============================================================
# CHART 3: BEHAVIORAL CHARACTERISTICS
# ============================================================
print("\n" + "=" * 80)
print("CHART 3: BEHAVIORAL CHARACTERISTICS")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Customer Tier Behavioral Characteristics', fontsize=16, fontweight='bold')

# 3a. Q-1 Visits
ax = axes[0, 0]
q1_visits = [df[df['Customer_Tier'] == tier]['Q-1 Visits'].mean() for tier in tier_order]
bars = ax.bar(tier_order, q1_visits, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average Visits', fontsize=11, fontweight='bold')
ax.set_title('Q-1 Visits by Tier\n(Visit Frequency)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, q1_visits):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3b. Distance from Property
ax = axes[0, 1]
distance = [df[df['Customer_Tier'] == tier]['Distance_From_Prop'].mean() for tier in tier_order]
bars = ax.bar(tier_order, distance, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average Distance (miles)', fontsize=11, fontweight='bold')
ax.set_title('Distance from Property by Tier\n(Proximity)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, distance):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{val:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3c. Age
ax = axes[0, 2]
age = [df[df['Customer_Tier'] == tier]['Age'].mean() for tier in tier_order]
bars = ax.bar(tier_order, age, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average Age (years)', fontsize=11, fontweight='bold')
ax.set_title('Customer Age by Tier\n(Demographics)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, age):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{val:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3d. PD Program enrollment
ax = axes[1, 0]
pd_program = [df[df['Customer_Tier'] == tier]['PD_Program'].mean() * 100 for tier in tier_order]
bars = ax.bar(tier_order, pd_program, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Enrollment Rate (%)', fontsize=11, fontweight='bold')
ax.set_title('PD Program Enrollment by Tier\n(Loyalty)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 105])
for bar, val in zip(bars, pd_program):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{val:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3e. Quarters per customer
ax = axes[1, 1]
quarters = [customer_mapping[customer_mapping['Customer_Tier'] == tier]['Quarter_Count'].mean() 
            for tier in tier_order]
bars = ax.bar(tier_order, quarters, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Average Quarters', fontsize=11, fontweight='bold')
ax.set_title('Customer Tenure by Tier\n(Avg Quarters with Data)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, quarters):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

# 3f. Spend per visit
ax = axes[1, 2]
spend_per_visit = []
for tier in tier_order:
    tier_df = df[df['Customer_Tier'] == tier]
    avg_spend = tier_df['ActualTheo'].mean()
    avg_visits = tier_df['Q-1 Visits'].mean()
    if avg_visits > 0:
        spend_per_visit.append(avg_spend / avg_visits)
    else:
        spend_per_visit.append(0)
bars = ax.bar(tier_order, spend_per_visit, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_ylabel('$ per Visit', fontsize=11, fontweight='bold')
ax.set_title('Spending per Visit by Tier\n(Efficiency)', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
for bar, val in zip(bars, spend_per_visit):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val:.0f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
chart3_path = results_dir / 'chart3_behavioral_characteristics.png'
plt.savefig(chart3_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {chart3_path.name}")

# ============================================================
# CHART 4: TIER COMPARISON DASHBOARD
# ============================================================
print("\n" + "=" * 80)
print("CHART 4: COMPREHENSIVE TIER COMPARISON")
print("=" * 80)

fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

# Title
fig.suptitle('Comprehensive Customer Tier Comparison Dashboard', 
             fontsize=18, fontweight='bold', y=0.98)

# 4a. Customer counts
ax1 = fig.add_subplot(gs[0, 0])
tier_counts_list = [tier_counts[t] for t in tier_order]
tier_colors_list = [tier_colors[t] for t in tier_order]
bars = ax1.barh(tier_order[::-1], tier_counts_list[::-1], color=tier_colors_list[::-1], 
                alpha=0.8, edgecolor='black', linewidth=1.5)
ax1.set_xlabel('Customers', fontsize=10, fontweight='bold')
ax1.set_title('Customer Count', fontsize=11, fontweight='bold')
ax1.grid(axis='x', alpha=0.3)
for bar, count in zip(bars, tier_counts_list[::-1]):
    width = bar.get_width()
    ax1.text(width, bar.get_y() + bar.get_height()/2.,
            f'{int(count):,}', ha='left', va='center', fontweight='bold', fontsize=9)

# 4b. Average spending
ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.barh(tier_order[::-1], avg_actual[::-1], color=tier_colors_list[::-1], 
                alpha=0.8, edgecolor='black', linewidth=1.5)
ax2.set_xlabel('Avg ActualTheo ($K)', fontsize=10, fontweight='bold')
ax2.set_title('Average Spending', fontsize=11, fontweight='bold')
ax2.grid(axis='x', alpha=0.3)
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}'))
for bar, val in zip(bars, avg_actual[::-1]):
    width = bar.get_width()
    ax2.text(width, bar.get_y() + bar.get_height()/2.,
            f' ${val:,.0f}', ha='left', va='center', fontweight='bold', fontsize=9)

# 4c. Visit frequency
ax3 = fig.add_subplot(gs[0, 2])
bars = ax3.barh(tier_order[::-1], q1_visits[::-1], color=tier_colors_list[::-1], 
                alpha=0.8, edgecolor='black', linewidth=1.5)
ax3.set_xlabel('Avg Visits', fontsize=10, fontweight='bold')
ax3.set_title('Visit Frequency', fontsize=11, fontweight='bold')
ax3.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, q1_visits[::-1]):
    width = bar.get_width()
    ax3.text(width, bar.get_y() + bar.get_height()/2.,
            f' {val:.1f}', ha='left', va='center', fontweight='bold', fontsize=9)

# 4d. Distance
ax4 = fig.add_subplot(gs[0, 3])
bars = ax4.barh(tier_order[::-1], distance[::-1], color=tier_colors_list[::-1], 
                alpha=0.8, edgecolor='black', linewidth=1.5)
ax4.set_xlabel('Avg Distance (mi)', fontsize=10, fontweight='bold')
ax4.set_title('Distance from Property', fontsize=11, fontweight='bold')
ax4.grid(axis='x', alpha=0.3)
for bar, val in zip(bars, distance[::-1]):
    width = bar.get_width()
    ax4.text(width, bar.get_y() + bar.get_height()/2.,
            f' {val:.0f}', ha='left', va='center', fontweight='bold', fontsize=9)

# 4e. Tier profile summary table
ax5 = fig.add_subplot(gs[1:3, :])
ax5.axis('off')

table_data = []
headers = ['Tier', 'Customers', '% Total', 'Avg Spending', 'Avg Visits', 'Distance', 'Age', 'PD Program']
for i, tier in enumerate(tier_order):
    row = [
        tier,
        f"{tier_counts.iloc[i]:,}",
        f"{tier_pct.iloc[i]:.1f}%",
        f"${avg_actual[i]:,.0f}",
        f"{q1_visits[i]:.1f}",
        f"{distance[i]:.0f} mi",
        f"{age[i]:.0f} yrs",
        f"{pd_program[i]:.1f}%"
    ]
    table_data.append(row)

table = ax5.table(cellText=table_data, colLabels=headers,
                 cellLoc='center', loc='center',
                 colWidths=[0.1, 0.12, 0.1, 0.15, 0.12, 0.12, 0.1, 0.13])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 3)

# Style header
for i in range(len(headers)):
    table[(0, i)].set_facecolor('#34495E')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style rows by tier
for i, tier in enumerate(tier_order):
    for j in range(len(headers)):
        table[(i+1, j)].set_facecolor(tier_colors[tier])
        table[(i+1, j)].set_alpha(0.3)
        if j == 0:  # Tier name column
            table[(i+1, j)].set_text_props(weight='bold')

ax5.set_title('Customer Tier Profile Summary', fontsize=14, fontweight='bold', pad=20)

# 4f. Key insights
ax6 = fig.add_subplot(gs[3, :])
ax6.axis('off')

insights = [
    "🎯 KEY INSIGHTS:",
    f"  • Whale customers (top 5%) generate {tier_value_pct[3]:.1f}% of total revenue",
    f"  • Whales visit {q1_visits[3]/q1_visits[0]:.1f}x more frequently than Low tier",
    f"  • High-value customers live closer: Whales avg {distance[3]:.0f} mi vs Low {distance[0]:.0f} mi",
    f"  • Mid tier is largest segment: {tier_pct.iloc[1]:.1f}% of customers",
    f"  • Spending scales dramatically: Whale avg ${avg_actual[3]:,.0f} vs Low ${avg_actual[0]:,.0f} ({avg_actual[3]/avg_actual[0]:.0f}x)",
]

insights_text = '\n'.join(insights)
ax6.text(0.5, 0.5, insights_text, ha='center', va='center',
        fontsize=12, family='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()
chart4_path = results_dir / 'chart4_comprehensive_comparison.png'
plt.savefig(chart4_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {chart4_path.name}")

# ============================================================
# CHART 5: VALUE ANALYSIS
# ============================================================
print("\n" + "=" * 80)
print("CHART 5: VALUE ANALYSIS")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Customer Tier Value Analysis', fontsize=16, fontweight='bold')

# 5a. Total value by tier
ax = axes[0, 0]
bars = ax.bar(tier_order, tier_total_values, color=[tier_colors[t] for t in tier_order], alpha=0.8, 
             edgecolor='black', linewidth=1.5)
ax.set_ylabel('Total Value ($)', fontsize=11, fontweight='bold')
ax.set_title('Total Revenue by Tier', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
for bar, val in zip(bars, tier_total_values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val/1e6:.1f}M', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 5b. Value per customer
ax = axes[0, 1]
value_per_customer = [tier_total_values[i]/tier_counts.iloc[i] for i in range(len(tier_order))]
bars = ax.bar(tier_order, value_per_customer, color=[tier_colors[t] for t in tier_order], alpha=0.8,
             edgecolor='black', linewidth=1.5)
ax.set_ylabel('Value per Customer ($)', fontsize=11, fontweight='bold')
ax.set_title('Average Value per Customer by Tier', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1000:.0f}K'))
for bar, val in zip(bars, value_per_customer):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'${val:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 5c. Cumulative value concentration
ax = axes[1, 0]
cumulative_customers = tier_counts.cumsum()
cumulative_value = np.cumsum(tier_total_values)
cumulative_customer_pct = cumulative_customers / cumulative_customers.iloc[-1] * 100
cumulative_value_pct = cumulative_value / cumulative_value[-1] * 100

ax.plot(cumulative_customer_pct, cumulative_value_pct, marker='o', linewidth=3, 
       markersize=10, color='#C73E1D', label='Actual')
ax.plot([0, 100], [0, 100], linestyle='--', color='gray', linewidth=2, label='Equal Distribution')
ax.fill_between(cumulative_customer_pct, cumulative_value_pct, alpha=0.3, color='#C73E1D')
ax.set_xlabel('Cumulative % of Customers', fontsize=11, fontweight='bold')
ax.set_ylabel('Cumulative % of Value', fontsize=11, fontweight='bold')
ax.set_title('Value Concentration Curve\n(Pareto Analysis)', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=10)
for i, (cust_pct, val_pct) in enumerate(zip(cumulative_customer_pct, cumulative_value_pct)):
    ax.annotate(f'{tier_order[i]}\n{cust_pct:.0f}% / {val_pct:.0f}%',
               xy=(cust_pct, val_pct), xytext=(10, 10),
               textcoords='offset points', fontsize=9, fontweight='bold')

# 5d. Tier contribution breakdown
ax = axes[1, 1]
x = np.arange(len(tier_order))
width = 0.25
customers_pct = tier_pct.values
records_pct = [df[df['Customer_Tier'] == tier].shape[0]/len(df)*100 for tier in tier_order]
value_pct_list = tier_value_pct

bars1 = ax.bar(x - width, customers_pct, width, label='% Customers', alpha=0.8)
bars2 = ax.bar(x, records_pct, width, label='% Records', alpha=0.8)
bars3 = ax.bar(x + width, value_pct_list, width, label='% Value', alpha=0.8)

ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
ax.set_title('Tier Contribution Breakdown\n(Customers vs Records vs Value)', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(tier_order)
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
chart5_path = results_dir / 'chart5_value_analysis.png'
plt.savefig(chart5_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Saved: {chart5_path.name}")

# ============================================================
# SUMMARY
# ============================================================
print("\n" + "=" * 80)
print("✅ ALL CUSTOMER LEVEL CHARTS GENERATED")
print("=" * 80)

print(f"\n📊 Charts Created:")
print(f"  1. chart1_customer_distribution.png - Overview of customer distribution")
print(f"  2. chart2_spending_characteristics.png - Spending patterns by tier")
print(f"  3. chart3_behavioral_characteristics.png - Behavioral differences")
print(f"  4. chart4_comprehensive_comparison.png - Complete dashboard view")
print(f"  5. chart5_value_analysis.png - Value concentration analysis")

print(f"\n📍 Location: {results_dir}")

print(f"\n🎯 Summary Statistics:")
print(f"  Total Customers: {len(customer_mapping):,}")
print(f"  Total Records: {len(df):,}")
print(f"  ")
for i, tier in enumerate(tier_order):
    print(f"  {tier:6s}: {tier_counts.iloc[i]:6,} customers ({tier_pct.iloc[i]:5.1f}%) | Avg: ${avg_actual[i]:7,.0f} | Visits: {q1_visits[i]:5.1f}")

print("\n✅ Visualization complete!")
