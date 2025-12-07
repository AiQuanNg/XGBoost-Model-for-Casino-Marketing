import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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
print("STRATEGY COMPARISON - FEATURE ENGINEERING")
print("=" * 80)

# ============================================================
# LOAD ALL STRATEGIES
# ============================================================
strategies = {
    'Baseline (8 features)': {
        'X_train': 'X_train.csv',
        'y_train': 'y_train.csv',
        'X_test': 'X_test.csv',
        'y_test': 'y_test.csv',
        'n_features': 8
    },
    'Strategy 1 (13 features)': {
        'X_train': 'X_train_strategy1.csv',
        'y_train': 'y_train_strategy1.csv',
        'X_test': 'X_test_strategy1.csv',
        'y_test': 'y_test_strategy1.csv',
        'n_features': 13
    },
    'Strategy 2 (8 features)': {
        'X_train': 'X_train_strategy2.csv',
        'y_train': 'y_train_strategy2.csv',
        'X_test': 'X_test_strategy2.csv',
        'y_test': 'y_test_strategy2.csv',
        'n_features': 8
    },
    'Strategy 3 (10 features)': {
        'X_train': 'X_train_strategy3.csv',
        'y_train': 'y_train_strategy3.csv',
        'X_test': 'X_test_strategy3.csv',
        'y_test': 'y_test_strategy3.csv',
        'n_features': 10
    }
}

results_summary = []

# ============================================================
# TRAIN AND EVALUATE EACH STRATEGY
# ============================================================
for strategy_name, files in strategies.items():
    print(f"\n" + "=" * 80)
    print(f"TRAINING: {strategy_name}")
    print("=" * 80)
    
    try:
        # Load data
        print(f"\n📊 Loading data...")
        X_train = pd.read_csv(data_dir / files['X_train'])
        y_train = pd.read_csv(data_dir / files['y_train']).squeeze()
        X_test = pd.read_csv(data_dir / files['X_test'])
        y_test = pd.read_csv(data_dir / files['y_test']).squeeze()
        
        print(f"   Train: {X_train.shape}, Test: {X_test.shape}")
        print(f"   Features ({files['n_features']}): {list(X_train.columns)}")
        
        # Train model with same hyperparameters for fair comparison
        print(f"\n🤖 Training XGBoost model...")
        model = xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            random_state=42,
            verbosity=0,
            early_stopping_rounds=20
        )
        
        # Fit with validation
        eval_set = [(X_train, y_train), (X_test, y_test)]
        model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
        
        print(f"✅ Training complete!")
        print(f"   Best iteration: {model.best_iteration if hasattr(model, 'best_iteration') else 'N/A'}")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Metrics
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100
        
        # Accuracy metrics
        errors = np.abs(y_test - y_pred)
        pct_errors = np.abs((y_test - y_pred) / (y_test + 1)) * 100
        
        acc_10 = (pct_errors <= 10).sum() / len(pct_errors) * 100
        acc_20 = (pct_errors <= 20).sum() / len(pct_errors) * 100
        acc_30 = (pct_errors <= 30).sum() / len(pct_errors) * 100
        
        print(f"\n📊 Performance Metrics:")
        print(f"   R² Score:      {r2:.4f}")
        print(f"   RMSE:          ${rmse:,.2f}")
        print(f"   MAE:           ${mae:,.2f}")
        print(f"   MAPE:          {mape:.2f}%")
        print(f"   Accuracy ±10%: {acc_10:.1f}%")
        print(f"   Accuracy ±20%: {acc_20:.1f}%")
        print(f"   Accuracy ±30%: {acc_30:.1f}%")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\n🎯 Top 5 Features:")
        for idx, row in feature_importance.head(5).iterrows():
            print(f"   {row['feature']:<30} {row['importance']:.4f}")
        
        # Store results
        results_summary.append({
            'Strategy': strategy_name,
            'Features': files['n_features'],
            'R2': r2,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'Acc_10%': acc_10,
            'Acc_20%': acc_20,
            'Acc_30%': acc_30,
            'Best_Iteration': model.best_iteration if hasattr(model, 'best_iteration') else 500
        })
        
        # Save model
        model_path = models_dir / f'model_{strategy_name.replace(" ", "_").replace("(", "").replace(")", "")}.pkl'
        joblib.dump(model, model_path)
        
        # Save feature importance
        importance_path = results_dir / f'importance_{strategy_name.replace(" ", "_").replace("(", "").replace(")", "")}.csv'
        feature_importance.to_csv(importance_path, index=False)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        continue

# ============================================================
# COMPARISON SUMMARY
# ============================================================
print(f"\n" + "=" * 80)
print("STRATEGY COMPARISON SUMMARY")
print("=" * 80)

results_df = pd.DataFrame(results_summary)

# Calculate improvements vs baseline
baseline_r2 = results_df[results_df['Strategy'].str.contains('Baseline')]['R2'].values[0]
baseline_rmse = results_df[results_df['Strategy'].str.contains('Baseline')]['RMSE'].values[0]

results_df['R2_Improvement'] = ((results_df['R2'] - baseline_r2) / baseline_r2) * 100
results_df['RMSE_Improvement'] = ((baseline_rmse - results_df['RMSE']) / baseline_rmse) * 100

print(f"\n" + results_df.to_string(index=False))

# Find best strategy
best_strategy = results_df.loc[results_df['R2'].idxmax()]
print(f"\n🏆 BEST STRATEGY: {best_strategy['Strategy']}")
print(f"   R² Score:      {best_strategy['R2']:.4f} ({best_strategy['R2_Improvement']:+.2f}% vs baseline)")
print(f"   RMSE:          ${best_strategy['RMSE']:,.2f} ({best_strategy['RMSE_Improvement']:+.2f}% vs baseline)")
print(f"   Accuracy ±20%: {best_strategy['Acc_20%']:.1f}%")

# Save comparison
comparison_path = results_dir / 'strategy_comparison.csv'
results_df.to_csv(comparison_path, index=False)
print(f"\n💾 Comparison saved to: {comparison_path}")

# ============================================================
# VISUALIZATIONS
# ============================================================
print(f"\n" + "=" * 80)
print("CREATING VISUALIZATIONS")
print("=" * 80)

# Plot 1: R² Comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# R² Score
ax1 = axes[0, 0]
colors = ['red' if 'Baseline' in s else 'green' for s in results_df['Strategy']]
ax1.barh(results_df['Strategy'], results_df['R2'], color=colors, alpha=0.7)
ax1.set_xlabel('R² Score')
ax1.set_title('R² Score Comparison')
ax1.grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['R2']):
    ax1.text(v, i, f' {v:.4f}', va='center')

# RMSE
ax2 = axes[0, 1]
colors = ['red' if 'Baseline' in s else 'green' for s in results_df['Strategy']]
ax2.barh(results_df['Strategy'], results_df['RMSE'], color=colors, alpha=0.7)
ax2.set_xlabel('RMSE ($)')
ax2.set_title('RMSE Comparison (Lower is Better)')
ax2.grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['RMSE']):
    ax2.text(v, i, f' ${v:,.0f}', va='center')

# Accuracy ±20%
ax3 = axes[1, 0]
colors = ['red' if 'Baseline' in s else 'green' for s in results_df['Strategy']]
ax3.barh(results_df['Strategy'], results_df['Acc_20%'], color=colors, alpha=0.7)
ax3.set_xlabel('Accuracy ±20% (%)')
ax3.set_title('Prediction Accuracy (±20% tolerance)')
ax3.grid(axis='x', alpha=0.3)
for i, v in enumerate(results_df['Acc_20%']):
    ax3.text(v, i, f' {v:.1f}%', va='center')

# Improvement vs Baseline
ax4 = axes[1, 1]
improvement_data = results_df[~results_df['Strategy'].str.contains('Baseline')]
colors_imp = ['green' if x > 0 else 'red' for x in improvement_data['R2_Improvement']]
ax4.barh(improvement_data['Strategy'], improvement_data['R2_Improvement'], color=colors_imp, alpha=0.7)
ax4.set_xlabel('R² Improvement vs Baseline (%)')
ax4.set_title('Improvement Over Baseline')
ax4.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax4.grid(axis='x', alpha=0.3)
for i, v in enumerate(improvement_data['R2_Improvement']):
    ax4.text(v, i, f' {v:+.1f}%', va='center')

plt.tight_layout()
viz_path = results_dir / 'strategy_comparison.png'
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Visualizations saved to: {viz_path}")

# ============================================================
# RECOMMENDATIONS
# ============================================================
print(f"\n" + "=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)

print(f"\n💡 Based on the results:")

if best_strategy['R2_Improvement'] > 5:
    print(f"\n✅ SIGNIFICANT IMPROVEMENT:")
    print(f"   {best_strategy['Strategy']} shows {best_strategy['R2_Improvement']:.1f}% improvement")
    print(f"   Recommend: Proceed with this strategy for production")
elif best_strategy['R2_Improvement'] > 2:
    print(f"\n👍 MODERATE IMPROVEMENT:")
    print(f"   {best_strategy['Strategy']} shows {best_strategy['R2_Improvement']:.1f}% improvement")
    print(f"   Recommend: Consider combining with hyperparameter tuning")
else:
    print(f"\n⚠️ MINIMAL IMPROVEMENT:")
    print(f"   Best strategy only shows {best_strategy['R2_Improvement']:.1f}% improvement")
    print(f"   Recommend: Try Phase 2 (segmentation + tuning) instead")

print(f"\n🎯 Next Steps:")
if best_strategy['R2'] < 0.65:
    print(f"   1. Implement customer segmentation (separate models)")
    print(f"   2. Hyperparameter tuning with best features")
    print(f"   3. Consider ensemble methods")
elif best_strategy['R2'] < 0.70:
    print(f"   1. Fine-tune hyperparameters with best features")
    print(f"   2. Add segment-specific models for whales")
    print(f"   3. Consider stacking/blending models")
else:
    print(f"   1. Model is performing well (R² > 0.70)")
    print(f"   2. Focus on production deployment")
    print(f"   3. Monitor model performance over time")

print(f"\n" + "=" * 80)
print("✅ STRATEGY COMPARISON COMPLETE!")
print("=" * 80)
