import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Setup paths
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results'
models_dir = project_root / 'models'

# Create directories if they don't exist
results_dir.mkdir(exist_ok=True)
models_dir.mkdir(exist_ok=True)

print("=" * 80)
print("XGBOOST REGRESSOR WITH EARLY STOPPING & VALIDATION")
print("=" * 80)

# ============================================================
# 1. LOAD DATA WITH TIME-BASED SPLIT
# ============================================================
print(f"\n📊 Loading data from: {data_dir}")

X_train = pd.read_csv(data_dir / 'X_train.csv')
y_train = pd.read_csv(data_dir / 'y_train.csv').squeeze()
X_test = pd.read_csv(data_dir / 'X_test.csv')
y_test = pd.read_csv(data_dir / 'y_test.csv').squeeze()

print(f"✅ Data loaded successfully!")
print(f"   X_train shape: {X_train.shape} (Quarters 1-6)")
print(f"   X_test shape:  {X_test.shape} (Quarters 7-8)")

# ============================================================
# 2. CREATE VALIDATION SET (WEEK 1 IMPROVEMENT #1)
# ============================================================
print(f"\n" + "=" * 80)
print("CREATING VALIDATION SET FROM TRAINING DATA")
print("=" * 80)

# Load full processed data to create proper time-based validation split
df = pd.read_csv(data_dir / 'processed_data.csv')

# Recreate time index
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
df['quarter_num'] = df['QuarterName'].map(quarter_mapping)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

# Time-based split:
# Train: Quarters 1-5
# Validation: Quarter 6
# Test: Quarters 7-8
train_df = df[df['time_index'] <= 5].copy()
val_df = df[df['time_index'] == 6].copy()
test_df = df[df['time_index'] > 6].copy()

X_train_split = train_df[feature_cols]
y_train_split = train_df['ActualTheo']

X_val = val_df[feature_cols]
y_val = val_df['ActualTheo']

X_test_split = test_df[feature_cols]
y_test_split = test_df['ActualTheo']

print(f"\n📊 Time-Based Data Split:")
print(f"   Training set:   {len(X_train_split):>6,} samples (Quarters 1-5)")
print(f"   Validation set: {len(X_val):>6,} samples (Quarter 6)")
print(f"   Test set:       {len(X_test_split):>6,} samples (Quarters 7-8)")

print(f"\n📅 Quarter Distribution:")
print(f"   Train quarters:      {sorted(train_df['time_index'].unique())}")
print(f"   Validation quarters: {sorted(val_df['time_index'].unique())}")
print(f"   Test quarters:       {sorted(test_df['time_index'].unique())}")

# ============================================================
# 3. BASELINE MODEL (WITHOUT EARLY STOPPING)
# ============================================================
print(f"\n" + "=" * 80)
print("BASELINE MODEL (No Early Stopping)")
print("=" * 80)

print(f"\n🤖 Training baseline model...")
baseline_model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
    verbosity=0
)

baseline_model.fit(X_train_split, y_train_split)
print(f"✅ Baseline training complete!")

# Evaluate baseline
y_pred_baseline_val = baseline_model.predict(X_val)
y_pred_baseline_test = baseline_model.predict(X_test_split)

print(f"\n📊 Baseline Performance:")
print(f"\n{'Metric':<25} {'Validation':<15} {'Test':<15}")
print(f"{'-'*55}")

baseline_r2_val = r2_score(y_val, y_pred_baseline_val)
baseline_rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_baseline_val))
baseline_mae_val = mean_absolute_error(y_val, y_pred_baseline_val)

baseline_r2_test = r2_score(y_test_split, y_pred_baseline_test)
baseline_rmse_test = np.sqrt(mean_squared_error(y_test_split, y_pred_baseline_test))
baseline_mae_test = mean_absolute_error(y_test_split, y_pred_baseline_test)

print(f"{'R² Score':<25} {baseline_r2_val:<15.4f} {baseline_r2_test:<15.4f}")
print(f"{'RMSE':<25} ${baseline_rmse_val:<14,.2f} ${baseline_rmse_test:<14,.2f}")
print(f"{'MAE':<25} ${baseline_mae_val:<14,.2f} ${baseline_mae_test:<14,.2f}")

# ============================================================
# 4. IMPROVED MODEL WITH EARLY STOPPING (WEEK 1 IMPROVEMENT #2)
# ============================================================
print(f"\n" + "=" * 80)
print("IMPROVED MODEL (With Early Stopping & Validation)")
print("=" * 80)

print(f"\n🤖 Training improved model with early stopping...")
print(f"   Monitoring validation set for early stopping...")
print(f"   Will stop if no improvement for 20 rounds...")

improved_model = xgb.XGBRegressor(
    n_estimators=500,  # Set high, early stopping will find optimal
    learning_rate=0.05,  # Lower learning rate for better generalization
    max_depth=5,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    random_state=42,
    verbosity=1,
    early_stopping_rounds=20
)

# Fit with validation monitoring
eval_set = [(X_train_split, y_train_split), (X_val, y_val)]
improved_model.fit(
    X_train_split, 
    y_train_split,
    eval_set=eval_set,
    verbose=50  # Print progress every 50 rounds
)

print(f"\n✅ Improved model training complete!")

# Check if early stopping was used
if hasattr(improved_model, 'best_iteration') and improved_model.best_iteration > 0:
    print(f"   Best iteration: {improved_model.best_iteration}")
    print(f"   Training stopped early at iteration {improved_model.best_iteration}")
    best_iteration = improved_model.best_iteration
else:
    print(f"   Model trained for all 500 iterations (no early stopping)")
    best_iteration = 500

# Evaluate improved model
y_pred_improved_val = improved_model.predict(X_val)
y_pred_improved_test = improved_model.predict(X_test_split)

print(f"\n📊 Improved Model Performance:")
print(f"\n{'Metric':<25} {'Validation':<15} {'Test':<15}")
print(f"{'-'*55}")

improved_r2_val = r2_score(y_val, y_pred_improved_val)
improved_rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_improved_val))
improved_mae_val = mean_absolute_error(y_val, y_pred_improved_val)

improved_r2_test = r2_score(y_test_split, y_pred_improved_test)
improved_rmse_test = np.sqrt(mean_squared_error(y_test_split, y_pred_improved_test))
improved_mae_test = mean_absolute_error(y_test_split, y_pred_improved_test)

print(f"{'R² Score':<25} {improved_r2_val:<15.4f} {improved_r2_test:<15.4f}")
print(f"{'RMSE':<25} ${improved_rmse_val:<14,.2f} ${improved_rmse_test:<14,.2f}")
print(f"{'MAE':<25} ${improved_mae_val:<14,.2f} ${improved_mae_test:<14,.2f}")

# ============================================================
# 5. IMPROVEMENT ANALYSIS
# ============================================================
print(f"\n" + "=" * 80)
print("IMPROVEMENT ANALYSIS")
print("=" * 80)

improvement_r2 = ((improved_r2_test - baseline_r2_test) / baseline_r2_test) * 100
improvement_rmse = ((baseline_rmse_test - improved_rmse_test) / baseline_rmse_test) * 100
improvement_mae = ((baseline_mae_test - improved_mae_test) / baseline_mae_test) * 100

print(f"\n{'Metric':<25} {'Baseline':<15} {'Improved':<15} {'Change':<15}")
print(f"{'-'*70}")
print(f"{'R² Score':<25} {baseline_r2_test:<15.4f} {improved_r2_test:<15.4f} {improvement_r2:>+13.2f}%")
print(f"{'RMSE':<25} ${baseline_rmse_test:<14,.2f} ${improved_rmse_test:<14,.2f} {improvement_rmse:>+13.2f}%")
print(f"{'MAE':<25} ${baseline_mae_test:<14,.2f} ${improved_mae_test:<14,.2f} {improvement_mae:>+13.2f}%")

if improvement_r2 > 0:
    print(f"\n{'🎉 SUCCESS!':<25} Model improved by {improvement_r2:.2f}%")
else:
    print(f"\n{'⚠️ WARNING:':<25} Model did not improve. Consider feature engineering.")

# Check for overfitting
val_test_r2_diff = abs(improved_r2_val - improved_r2_test)
if val_test_r2_diff < 0.05:
    print(f"{'✅ GENERALIZATION:':<25} Good! Val/Test R² difference: {val_test_r2_diff:.4f}")
else:
    print(f"{'⚠️ OVERFITTING:':<25} Val/Test R² difference: {val_test_r2_diff:.4f}")

# ============================================================
# 6. LEARNING CURVES
# ============================================================
print(f"\n" + "=" * 80)
print("GENERATING LEARNING CURVES")
print("=" * 80)

# Extract training history
results = improved_model.evals_result()
train_rmse = results['validation_0']['rmse']
val_rmse = results['validation_1']['rmse']
epochs = range(len(train_rmse))

# Find best iteration manually if early stopping didn't trigger
if best_iteration == 500:
    best_iteration = np.argmin(val_rmse)
    print(f"   Manually identified best iteration: {best_iteration}")

# Plot learning curves
plt.figure(figsize=(12, 5))

# RMSE learning curve
plt.subplot(1, 2, 1)
plt.plot(epochs, train_rmse, label='Training RMSE', linewidth=2)
plt.plot(epochs, val_rmse, label='Validation RMSE', linewidth=2)
plt.axvline(x=best_iteration, color='red', linestyle='--', 
            label=f'Best Iteration ({best_iteration})')
plt.xlabel('Iteration')
plt.ylabel('RMSE ($)')
plt.title('Learning Curves: RMSE vs Iterations')
plt.legend()
plt.grid(True, alpha=0.3)

# Zoom into best iteration region
plt.subplot(1, 2, 2)
start_idx = max(0, best_iteration - 50)
end_idx = min(len(train_rmse), best_iteration + 50)
plt.plot(epochs[start_idx:end_idx], train_rmse[start_idx:end_idx], 
         label='Training RMSE', linewidth=2)
plt.plot(epochs[start_idx:end_idx], val_rmse[start_idx:end_idx], 
         label='Validation RMSE', linewidth=2)
plt.axvline(x=best_iteration, color='red', linestyle='--', 
            label=f'Best Iteration ({best_iteration})')
plt.xlabel('Iteration')
plt.ylabel('RMSE ($)')
plt.title('Learning Curves: Zoomed Around Best Iteration')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(results_dir / 'learning_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ Learning curves saved to: {results_dir / 'learning_curves.png'}")

# ============================================================
# 7. FEATURE IMPORTANCE COMPARISON
# ============================================================
print(f"\n" + "=" * 80)
print("FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

# Get feature importance from both models
baseline_importance = pd.DataFrame({
    'feature': X_train_split.columns,
    'baseline_importance': baseline_model.feature_importances_
})

improved_importance = pd.DataFrame({
    'feature': X_train_split.columns,
    'improved_importance': improved_model.feature_importances_
})

feature_comparison = baseline_importance.merge(improved_importance, on='feature')
feature_comparison['change'] = (
    feature_comparison['improved_importance'] - feature_comparison['baseline_importance']
)
feature_comparison = feature_comparison.sort_values('improved_importance', ascending=False)

print(f"\n🎯 Feature Importance Comparison:")
print(f"\n{'Feature':<25} {'Baseline':<12} {'Improved':<12} {'Change':<12}")
print(f"{'-'*65}")

for _, row in feature_comparison.iterrows():
    change_str = f"{row['change']:+.4f}" if row['change'] != 0 else "0.0000"
    bar_length = int(row['improved_importance'] * 50)
    bar = '█' * bar_length
    print(f"{row['feature']:<25} {row['baseline_importance']:<12.4f} "
          f"{row['improved_importance']:<12.4f} {change_str:<12}")
    print(f"{'':25} {bar}")

# ============================================================
# 8. PREDICTION ACCURACY ANALYSIS
# ============================================================
print(f"\n" + "=" * 80)
print("PREDICTION ACCURACY ANALYSIS")
print("=" * 80)

# Create predictions dataframe
predictions_df = pd.DataFrame({
    'Actual': y_test_split.values,
    'Baseline_Pred': y_pred_baseline_test,
    'Improved_Pred': y_pred_improved_test,
    'Baseline_Error': np.abs(y_test_split.values - y_pred_baseline_test),
    'Improved_Error': np.abs(y_test_split.values - y_pred_improved_test),
    'Baseline_Pct_Error': np.abs((y_test_split.values - y_pred_baseline_test) / (y_test_split.values + 1)) * 100,
    'Improved_Pct_Error': np.abs((y_test_split.values - y_pred_improved_test) / (y_test_split.values + 1)) * 100
})

# Calculate accuracy at different tolerances
tolerances = [5, 10, 15, 20, 25, 30]

print(f"\n📊 Prediction Accuracy by Tolerance:")
print(f"\n{'Tolerance':<12} {'Baseline':<15} {'Improved':<15} {'Improvement':<15}")
print(f"{'-'*65}")

for tol in tolerances:
    baseline_acc = (predictions_df['Baseline_Pct_Error'] <= tol).sum() / len(predictions_df) * 100
    improved_acc = (predictions_df['Improved_Pct_Error'] <= tol).sum() / len(predictions_df) * 100
    diff = improved_acc - baseline_acc
    
    print(f"Within {tol}%{'':<4} {baseline_acc:<14.1f}% {improved_acc:<14.1f}% {diff:>+13.1f}%")

# ============================================================
# 9. SAVE RESULTS
# ============================================================
print(f"\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Save improved model
model_path = models_dir / 'xgboost_regressor_improved.pkl'
joblib.dump(improved_model, model_path)
print(f"✅ Improved model saved to: {model_path}")

# Save baseline for comparison
baseline_path = models_dir / 'xgboost_regressor_baseline.pkl'
joblib.dump(baseline_model, baseline_path)
print(f"✅ Baseline model saved to: {baseline_path}")

# Save predictions
predictions_path = results_dir / 'predictions_comparison.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f"✅ Predictions saved to: {predictions_path}")

# Save feature importance
importance_path = results_dir / 'feature_importance_comparison.csv'
feature_comparison.to_csv(importance_path, index=False)
print(f"✅ Feature importance saved to: {importance_path}")

# Save metrics summary
metrics_summary = pd.DataFrame({
    'Model': ['Baseline', 'Improved'],
    'R2_Validation': [baseline_r2_val, improved_r2_val],
    'R2_Test': [baseline_r2_test, improved_r2_test],
    'RMSE_Validation': [baseline_rmse_val, improved_rmse_val],
    'RMSE_Test': [baseline_rmse_test, improved_rmse_test],
    'MAE_Validation': [baseline_mae_val, improved_mae_val],
    'MAE_Test': [baseline_mae_test, improved_mae_test],
    'Best_Iteration': [100, best_iteration]
})

metrics_path = results_dir / 'week1_improvement_metrics.csv'
metrics_summary.to_csv(metrics_path, index=False)
print(f"✅ Metrics summary saved to: {metrics_path}")

# Save detailed report
report_path = results_dir / 'week1_improvement_report.txt'
with open(report_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("WEEK 1 IMPROVEMENT REPORT\n")
    f.write("Time-Based Validation + Early Stopping\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("DATA SPLIT:\n")
    f.write(f"  Training:   {len(X_train_split):,} samples (Quarters 1-5)\n")
    f.write(f"  Validation: {len(X_val):,} samples (Quarter 6)\n")
    f.write(f"  Test:       {len(X_test_split):,} samples (Quarters 7-8)\n\n")
    
    f.write("BASELINE MODEL:\n")
    f.write(f"  n_estimators: 100 (fixed)\n")
    f.write(f"  learning_rate: 0.1\n")
    f.write(f"  max_depth: 4\n")
    f.write(f"  Test R²: {baseline_r2_test:.4f}\n")
    f.write(f"  Test RMSE: ${baseline_rmse_test:,.2f}\n\n")
    
    f.write("IMPROVED MODEL:\n")
    f.write(f"  n_estimators: 500 (with early stopping)\n")
    f.write(f"  learning_rate: 0.05\n")
    f.write(f"  max_depth: 5\n")
    f.write(f"  early_stopping_rounds: 20\n")
    f.write(f"  Best iteration: {best_iteration}\n")
    f.write(f"  Test R²: {improved_r2_test:.4f}\n")
    f.write(f"  Test RMSE: ${improved_rmse_test:,.2f}\n\n")
    
    f.write("IMPROVEMENT:\n")
    f.write(f"  R² improvement: {improvement_r2:+.2f}%\n")
    f.write(f"  RMSE improvement: {improvement_rmse:+.2f}%\n")
    f.write(f"  MAE improvement: {improvement_mae:+.2f}%\n\n")
    
    f.write("GENERALIZATION:\n")
    f.write(f"  Val/Test R² difference: {val_test_r2_diff:.4f}\n")
    if val_test_r2_diff < 0.05:
        f.write(f"  Status: ✅ Good generalization\n\n")
    else:
        f.write(f"  Status: ⚠️ Possible overfitting\n\n")
    
    f.write("TOP 3 FEATURES:\n")
    for i, (idx, row) in enumerate(feature_comparison.head(3).iterrows(), 1):
        f.write(f"  {i}. {row['feature']}: {row['improved_importance']:.4f}\n")

print(f"✅ Detailed report saved to: {report_path}")

print(f"\n{'=' * 80}")
print(f"✅ WEEK 1 IMPROVEMENTS COMPLETE!")
print(f"{'=' * 80}\n")

print(f"📊 Summary:")
print(f"   R² improved by: {improvement_r2:+.2f}%")
print(f"   RMSE improved by: {improvement_rmse:+.2f}%")
print(f"   Best iteration: {best_iteration} (out of 500)")
if best_iteration < 500:
    print(f"   Early stopping prevented overfitting by stopping at optimal point")
else:
    print(f"   Model used all 500 iterations - consider increasing n_estimators")

print(f"\n📁 All results saved in:")
print(f"   - {results_dir}")
print(f"   - {models_dir}")

print(f"\n🎯 Next Steps (Week 2):")
print(f"   1. Review learning curves: {results_dir / 'learning_curves.png'}")
print(f"   2. Analyze feature importance changes")
print(f"   3. Implement feature engineering (momentum, trends)")
print(f"   4. Run hyperparameter tuning with TimeSeriesSplit")