# ============================================================
# BASELINE XGBOOST MODEL
# Time-Based Data Splitting + Baseline Training & Evaluation
# Phase 3.1: Establish baseline performance benchmark
# ============================================================

import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# SETUP
# ============================================================

# Setup paths
script_dir = Path(__file__).parent
project_root = script_dir.parent
data_dir = project_root / 'data'
results_dir = project_root / 'results' / 'baseline'
models_dir = project_root / 'models' / 'baseline'

# Create directories if they don't exist
results_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("BASELINE XGBOOST MODEL")
print("Time-Based Data Splitting + Training & Evaluation")
print("Phase 3.1: Establish Baseline Performance")
print("=" * 80)

# ============================================================
# 1. LOAD DATA & PERFORM TIME-BASED SPLIT
# ============================================================

print(f"\n📊 Loading data from: {data_dir}")

df = pd.read_csv(data_dir / 'processed_data.csv')

# Create time index for chronological ordering
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
df['quarter_num'] = df['QuarterName'].map(quarter_mapping)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

# Define feature columns
feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

# Time-based split:
# Train: Quarters 1-5 (earliest data)
# Validation: Quarter 6 (middle data)
# Test: Quarters 7-8 (latest data - future prediction)

print("\n" + "=" * 80)
print("PERFORMING TIME-BASED DATA SPLIT")
print("=" * 80)

train_df = df[df['time_index'] <= 5].copy()
val_df = df[df['time_index'] == 6].copy()
test_df = df[df['time_index'] > 6].copy()

X_train = train_df[feature_cols]
y_train = train_df['ActualTheo']

X_val = val_df[feature_cols]
y_val = val_df['ActualTheo']

X_test = test_df[feature_cols]
y_test = test_df['ActualTheo']

print(f"\n✅ Data loaded and split successfully!")
print(f"\n📊 Time-Based Data Split:")
print(f" Training set: {len(X_train):>6,} samples (Quarters 1-5)")
print(f" Validation set: {len(X_val):>6,} samples (Quarter 6)")
print(f" Test set: {len(X_test):>6,} samples (Quarters 7-8)")
print(f" Total: {len(X_train) + len(X_val) + len(X_test):>6,} samples")
print(f"\n📅 Quarter Distribution:")
print(f" Train quarters: {sorted(train_df['time_index'].unique())}")
print(f" Validation quarters: {sorted(val_df['time_index'].unique())}")
print(f" Test quarters: {sorted(test_df['time_index'].unique())}")

# ============================================================
# 2. BASELINE MODEL (NO EARLY STOPPING, SIMPLE CONFIG)
# ============================================================

print(f"\n" + "=" * 80)
print("BASELINE MODEL CONFIGURATION")
print("=" * 80)

print(f"\nHyperparameters:")
print(f" n_estimators: 100 (fixed trees)")
print(f" learning_rate: 0.1 (standard learning rate)")
print(f" max_depth: 4 (shallow trees to prevent overfitting)")
print(f" random_state: 42 (reproducibility)")
print(f" No regularization applied")
print(f" No early stopping")

print(f"\n🤖 Training baseline model...")

baseline_model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    random_state=42,
    verbosity=0
)

baseline_model.fit(X_train, y_train)

print(f"✅ Baseline model training complete!")

# ============================================================
# 3. EVALUATE BASELINE MODEL
# ============================================================

print(f"\n" + "=" * 80)
print("BASELINE MODEL EVALUATION")
print("=" * 80)

# Generate predictions on all sets
y_pred_train = baseline_model.predict(X_train)
y_pred_val = baseline_model.predict(X_val)
y_pred_test = baseline_model.predict(X_test)

# Calculate metrics
print(f"\nCalculating evaluation metrics...")

metrics = {}

for set_name, X_set, y_set, y_pred in [
    ('Train', X_train, y_train, y_pred_train),
    ('Validation', X_val, y_val, y_pred_val),
    ('Test', X_test, y_test, y_pred_test)
]:
    metrics[set_name] = {
        'R2': r2_score(y_set, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_set, y_pred)),
        'MAE': mean_absolute_error(y_set, y_pred),
        'MAPE': np.mean(np.abs((y_set - y_pred) / (y_set + 1))) * 100  # +1 to avoid division by zero
    }

# Display metrics
print(f"\n{'Metric':<15} {'Train':<15} {'Validation':<15} {'Test':<15}")
print(f"{'-'*60}")

for metric_name in ['R2', 'RMSE', 'MAE', 'MAPE']:
    train_val = metrics['Train'][metric_name]
    val_val = metrics['Validation'][metric_name]
    test_val = metrics['Test'][metric_name]
    
    if metric_name in ['RMSE', 'MAE']:
        print(f"{metric_name:<15} ${train_val:<14,.2f} ${val_val:<14,.2f} ${test_val:<14,.2f}")
    elif metric_name == 'MAPE':
        print(f"{metric_name:<15} {train_val:<14.2f}% {val_val:<14.2f}% {test_val:<14.2f}%")
    else:  # R2
        print(f"{metric_name:<15} {train_val:<15.4f} {val_val:<15.4f} {test_val:<15.4f}")

# ============================================================
# 4. OVERFITTING ANALYSIS
# ============================================================

print(f"\n" + "=" * 80)
print("OVERFITTING ANALYSIS")
print("=" * 80)

train_r2 = metrics['Train']['R2']
val_r2 = metrics['Validation']['R2']
test_r2 = metrics['Test']['R2']

r2_train_val_diff = abs(train_r2 - val_r2)
r2_val_test_diff = abs(val_r2 - test_r2)

print(f"\n📊 R² Score Comparison:")
print(f" Training R²: {train_r2:.4f}")
print(f" Validation R²: {val_r2:.4f}")
print(f" Test R²: {test_r2:.4f}")

print(f"\n🔍 Overfitting Indicators:")
print(f" Train vs Val R² difference: {r2_train_val_diff:.4f}")
print(f" Val vs Test R² difference: {r2_val_test_diff:.4f}")

if r2_train_val_diff < 0.05 and r2_val_test_diff < 0.05:
    print(f" Status: ✅ GOOD (Model generalizes well)")
elif r2_train_val_diff < 0.10 and r2_val_test_diff < 0.10:
    print(f" Status: ⚠️ ACCEPTABLE (Minor overfitting detected)")
else:
    print(f" Status: ❌ SIGNIFICANT OVERFITTING (Large R² differences)")

# ============================================================
# 5. FEATURE IMPORTANCE
# ============================================================

print(f"\n" + "=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': baseline_model.feature_importances_
})

feature_importance = feature_importance.sort_values('importance', ascending=False)

print(f"\n🎯 Feature Importance Ranking (XGBoost Gain):")
print(f"\n{'Rank':<6} {'Feature':<25} {'Importance':<12} {'Cumulative':<12}")
print(f"{'-'*60}")

cumulative = 0
total_importance = feature_importance['importance'].sum()

for rank, (idx, row) in enumerate(feature_importance.iterrows(), 1):
    cumulative += row['importance']
    cumulative_pct = (cumulative / total_importance) * 100
    importance_pct = (row['importance'] / total_importance) * 100
    bar_length = int(importance_pct / 2)
    bar = '█' * bar_length
    
    print(f"{rank:<6} {row['feature']:<25} {importance_pct:<11.2f}% {cumulative_pct:<11.1f}%")
    print(f"{'':6} {bar}")

# ============================================================
# 6. PREDICTION ANALYSIS
# ============================================================

print(f"\n" + "=" * 80)
print("PREDICTION ACCURACY ANALYSIS")
print("=" * 80)

# Create predictions dataframe
predictions_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred_test,
    'Absolute_Error': np.abs(y_test.values - y_pred_test),
    'Percent_Error': np.abs((y_test.values - y_pred_test) / (y_test.values + 1)) * 100
})

# Calculate accuracy at different tolerances
tolerances = [5, 10, 15, 20, 25, 30]

print(f"\n📊 Prediction Accuracy by Tolerance Level:")
print(f"\n{'Tolerance':<12} {'Count':<12} {'Percentage':<12}")
print(f"{'-'*40}")

for tol in tolerances:
    count = (predictions_df['Percent_Error'] <= tol).sum()
    percentage = (count / len(predictions_df)) * 100
    print(f"Within {tol}%{'':<4} {count:<12} {percentage:<11.1f}%")

# Summary statistics
print(f"\n📈 Prediction Error Statistics:")
print(f" Mean Error: ${predictions_df['Absolute_Error'].mean():,.2f}")
print(f" Median Error: ${predictions_df['Absolute_Error'].median():,.2f}")
print(f" Std Dev Error: ${predictions_df['Absolute_Error'].std():,.2f}")
print(f" Min Error: ${predictions_df['Absolute_Error'].min():,.2f}")
print(f" Max Error: ${predictions_df['Absolute_Error'].max():,.2f}")

# ============================================================
# 7. SAVE RESULTS
# ============================================================

print(f"\n" + "=" * 80)
print("SAVING RESULTS")
print("=" * 80)

# Save baseline model
model_path = models_dir / 'xgboost_baseline.pkl'
joblib.dump(baseline_model, model_path)
print(f"✅ Baseline model saved to: {model_path}")

# Save predictions
predictions_path = results_dir / 'baseline_predictions.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f"✅ Predictions saved to: {predictions_path}")

# Save feature importance
importance_path = results_dir / 'baseline_feature_importance.csv'
feature_importance.to_csv(importance_path, index=False)
print(f"✅ Feature importance saved to: {importance_path}")

# Save metrics summary
metrics_summary = pd.DataFrame({
    'Metric': ['R2', 'RMSE', 'MAE', 'MAPE'],
    'Train': [metrics['Train']['R2'], metrics['Train']['RMSE'], 
              metrics['Train']['MAE'], metrics['Train']['MAPE']],
    'Validation': [metrics['Validation']['R2'], metrics['Validation']['RMSE'],
                   metrics['Validation']['MAE'], metrics['Validation']['MAPE']],
    'Test': [metrics['Test']['R2'], metrics['Test']['RMSE'],
             metrics['Test']['MAE'], metrics['Test']['MAPE']]
})

metrics_path = results_dir / 'baseline_metrics.csv'
metrics_summary.to_csv(metrics_path, index=False)
print(f"✅ Metrics summary saved to: {metrics_path}")

# Save detailed text report
report_path = results_dir / 'baseline_model_report.txt'

with open(report_path, 'w') as f:
    f.write("=" * 80 + "\n")
    f.write("BASELINE XGBOOST MODEL REPORT\n")
    f.write("Phase 3.1: Establish Performance Benchmark\n")
    f.write("=" * 80 + "\n\n")
    
    f.write("PROJECT CONTEXT:\n")
    f.write("This baseline model serves as a benchmark for comparison with improved\n")
    f.write("models in subsequent phases. It uses simple, standard hyperparameters\n")
    f.write("without regularization or early stopping.\n\n")
    
    f.write("DATA SPLIT:\n")
    f.write(f" Training: {len(X_train):,} samples (Quarters 1-5)\n")
    f.write(f" Validation: {len(X_val):,} samples (Quarter 6)\n")
    f.write(f" Test: {len(X_test):,} samples (Quarters 7-8)\n")
    f.write(f" Total: {len(X_train) + len(X_val) + len(X_test):,} samples\n\n")
    
    f.write("MODEL CONFIGURATION:\n")
    f.write(f" Algorithm: XGBoost Regression (Baseline)\n")
    f.write(f" n_estimators: 100\n")
    f.write(f" learning_rate: 0.1\n")
    f.write(f" max_depth: 4\n")
    f.write(f" random_state: 42\n")
    f.write(f" Regularization: None\n")
    f.write(f" Early Stopping: Disabled\n\n")
    
    f.write("MODEL PERFORMANCE:\n")
    f.write(f" Training R²: {metrics['Train']['R2']:.4f}\n")
    f.write(f" Validation R²: {metrics['Validation']['R2']:.4f}\n")
    f.write(f" Test R²: {metrics['Test']['R2']:.4f}\n\n")
    f.write(f" Test RMSE: ${metrics['Test']['RMSE']:,.2f}\n")
    f.write(f" Test MAE: ${metrics['Test']['MAE']:,.2f}\n")
    f.write(f" Test MAPE: {metrics['Test']['MAPE']:.2f}%\n\n")
    
    f.write("OVERFITTING ANALYSIS:\n")
    f.write(f" Train vs Val R² difference: {r2_train_val_diff:.4f}\n")
    f.write(f" Val vs Test R² difference: {r2_val_test_diff:.4f}\n")
    if r2_train_val_diff < 0.05 and r2_val_test_diff < 0.05:
        f.write(f" Status: ✅ GOOD - Model generalizes well\n\n")
    else:
        f.write(f" Status: ⚠️ OVERFITTING - R² differences indicate overfitting\n\n")
    
    f.write("TOP 3 MOST IMPORTANT FEATURES:\n")
    for i, (idx, row) in enumerate(feature_importance.head(3).iterrows(), 1):
        importance_pct = (row['importance'] / total_importance) * 100
        f.write(f" {i}. {row['feature']}: {importance_pct:.2f}%\n")
    
    f.write("\nPREDICTION ACCURACY (Test Set):\n")
    f.write(f" Within 5%: {(predictions_df['Percent_Error'] <= 5).sum()} / {len(predictions_df)} ({(predictions_df['Percent_Error'] <= 5).sum() / len(predictions_df) * 100:.1f}%)\n")
    f.write(f" Within 10%: {(predictions_df['Percent_Error'] <= 10).sum()} / {len(predictions_df)} ({(predictions_df['Percent_Error'] <= 10).sum() / len(predictions_df) * 100:.1f}%)\n")
    f.write(f" Within 20%: {(predictions_df['Percent_Error'] <= 20).sum()} / {len(predictions_df)} ({(predictions_df['Percent_Error'] <= 20).sum() / len(predictions_df) * 100:.1f}%)\n\n")
    
    f.write("KEY FINDINGS:\n")
    f.write(f" - Baseline establishes initial performance benchmark\n")
    f.write(f" - Model uses {len(feature_importance)} features across customer history and demographics\n")
    f.write(f" - Most predictive feature: {feature_importance.iloc[0]['feature']}\n")
    f.write(f" - Generalization: {'Good' if (r2_train_val_diff < 0.05) else 'Overfitting detected'}\n\n")
    
    f.write("NEXT STEPS (Phase 3.2):\n")
    f.write(f" 1. Improve baseline with regularization (subsample, colsample, gamma)\n")
    f.write(f" 2. Implement early stopping with validation monitoring\n")
    f.write(f" 3. Reduce learning rate for more nuanced learning\n")
    f.write(f" 4. Compare improved model performance with baseline\n")

print(f"✅ Detailed report saved to: {report_path}")

# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print(f"\n{'=' * 80}")
print(f"✅ BASELINE MODEL COMPLETE")
print(f"{'=' * 80}\n")

print(f"📊 Baseline Performance:")
print(f" Test R²: {metrics['Test']['R2']:.4f}")
print(f" Test RMSE: ${metrics['Test']['RMSE']:,.2f}")
print(f" Test MAE: ${metrics['Test']['MAE']:,.2f}")

print(f"\n📁 Results Location:")
print(f" Models: {models_dir}")
print(f" Results: {results_dir}")

print(f"\n📋 Output Files Generated:")
print(f" - xgboost_baseline.pkl (model file)")
print(f" - baseline_predictions.csv (test predictions)")
print(f" - baseline_feature_importance.csv (feature ranking)")
print(f" - baseline_metrics.csv (performance metrics)")
print(f" - baseline_model_report.txt (detailed analysis)")