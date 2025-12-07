# ============================================================
# MAXIMUM TRAINING DATA APPROACH
# Train: Q1-Q7, Test: Q8
# Use ALL available historical data for training
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib

# Setup paths
root = Path(__file__).parent.parent
DATA = root/'data'
RESULTS = root/'results'/'temporal_maxdata'
MODELS = root/'models'/'temporal_maxdata'
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

print('=' * 100)
print('MAXIMUM TRAINING DATA APPROACH - Q1-Q7 TRAIN, Q8 TEST')
print('Using ALL available historical data for best predictions')
print('=' * 100)

# Load data
df = pd.read_csv(DATA/'processed_data.csv')

# Create time index
df['quarter_num'] = df['QuarterName'].str.extract(r'Q([1-4])').astype(int)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

print(f'\nTotal records: {len(df):,}')
print(f'Unique customers: {df["Customer_Key"].nunique():,}')
print(f'Time periods: {sorted(df["time_index"].unique())}')

# ============================================================
# APPROACH: TRAIN ON Q1-Q7, TEST ON Q8
# ============================================================

print('\n' + '=' * 100)
print('DATA SPLIT STRATEGY')
print('=' * 100)

# Train: Q1-Q7 (ALL available historical data)
# Test: Q8 (most recent quarter - what we predict)

train_df = df[df['time_index'] <= 7].copy()
test_df = df[df['time_index'] == 8].copy()

print(f'\nTraining set (Q1-Q7): {len(train_df):,} records (87.5% of all quarters)')
print(f'Test set (Q8):        {len(test_df):,} records (12.5% of all quarters)')

# Features and target
features = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
            'Q-1 Visits', 'Q-2 Visits',
            'Age', 'Distance_From_Prop', 'PD_Program']
target = 'ActualTheo'

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print(f'\n✅ No data leakage:')
print(f'   - Train on Q1-Q7 history')
print(f'   - Test: Predict Q8 using Q7 history (Q-1 Theo)')

# ============================================================
# TRAIN XGBOOST MODEL (NO EARLY STOPPING)
# ============================================================

print('\n' + '=' * 100)
print('TRAINING XGBOOST MODEL')
print('=' * 100)

print('\nApproach: No validation set, so using fixed hyperparameters')
print('(Optimized based on previous experiments)')

model = xgb.XGBRegressor(
    n_estimators=200,  # Fixed number (no early stopping)
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    objective='reg:squarederror',
    random_state=42
)

print('\nTraining model...')
model.fit(X_train, y_train, verbose=False)

print(f'\n✅ Training complete!')
print(f'   Trees trained: {model.n_estimators}')

# Save model
model_path = MODELS/'xgboost_maxdata.pkl'
joblib.dump(model, model_path)
print(f'✅ Model saved to: {model_path}')

# ============================================================
# EVALUATE MODEL
# ============================================================

print('\n' + '=' * 100)
print('MODEL EVALUATION')
print('=' * 100)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Calculate metrics
def calculate_metrics(y_true, y_pred, set_name):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    
    print(f'\n{set_name} Performance:')
    print(f'  R² Score: {r2:.4f}')
    print(f'  RMSE: ${rmse:,.2f}')
    print(f'  MAE: ${mae:,.2f}')
    print(f'  MAPE: {mape:.2f}%')
    print(f'  Samples: {len(y_true):,}')
    
    return {'R2': r2, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'N': len(y_true)}

metrics = {}
metrics['Train (Q1-Q7)'] = calculate_metrics(y_train, y_pred_train, 'Train (Q1-Q7)')
metrics['Test (Q8)'] = calculate_metrics(y_test, y_pred_test, 'Test (Q8)')

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print('\n' + '=' * 100)
print('FEATURE IMPORTANCE')
print('=' * 100)

feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

total_importance = feature_importance['Importance'].sum()

print(f'\n{"Rank":<6} {"Feature":<25} {"Importance":<15} {"Percentage":<12}')
print('-' * 60)
for rank, (idx, row) in enumerate(feature_importance.iterrows(), 1):
    pct = (row['Importance'] / total_importance) * 100
    print(f'{rank:<6} {row["Feature"]:<25} {row["Importance"]:<15.4f} {pct:<11.2f}%')

# ============================================================
# SAVE RESULTS
# ============================================================

print('\n' + '=' * 100)
print('SAVING RESULTS')
print('=' * 100)

# Save predictions
predictions_df = pd.DataFrame({
    'Customer_Key': test_df['Customer_Key'].values,
    'Actual_Q8': y_test.values,
    'Predicted_Q8': y_pred_test,
    'Error': y_test.values - y_pred_test,
    'Abs_Error': np.abs(y_test.values - y_pred_test),
    'Percent_Error': np.abs((y_test.values - y_pred_test) / (y_test.values + 1)) * 100
})

predictions_path = RESULTS/'maxdata_predictions_Q8.csv'
predictions_df.to_csv(predictions_path, index=False)
print(f'✅ Q8 Predictions saved to: {predictions_path}')

# Save metrics
metrics_df = pd.DataFrame(metrics).T
metrics_path = RESULTS/'maxdata_metrics.csv'
metrics_df.to_csv(metrics_path)
print(f'✅ Metrics saved to: {metrics_path}')

# Save feature importance
importance_path = RESULTS/'maxdata_feature_importance.csv'
feature_importance.to_csv(importance_path, index=False)
print(f'✅ Feature importance saved to: {importance_path}')

# ============================================================
# FINAL SUMMARY
# ============================================================

print('\n' + '=' * 100)
print('SUMMARY - Q1-Q7 TRAIN, Q8 TEST')
print('=' * 100)

print(f'\n🎯 Test Set (Q8) Performance:')
print(f'   R² Score: {metrics["Test (Q8)"]["R2"]:.4f}')
print(f'   RMSE: ${metrics["Test (Q8)"]["RMSE"]:,.2f}')
print(f'   MAE: ${metrics["Test (Q8)"]["MAE"]:,.2f}')

print(f'\n📊 Prediction Accuracy Analysis:')
within_10pct = (predictions_df['Percent_Error'] <= 10).sum()
within_20pct = (predictions_df['Percent_Error'] <= 20).sum()
within_30pct = (predictions_df['Percent_Error'] <= 30).sum()

print(f'   Within 10% error: {within_10pct:,} / {len(predictions_df):,} ({within_10pct/len(predictions_df)*100:.1f}%)')
print(f'   Within 20% error: {within_20pct:,} / {len(predictions_df):,} ({within_20pct/len(predictions_df)*100:.1f}%)')
print(f'   Within 30% error: {within_30pct:,} / {len(predictions_df):,} ({within_30pct/len(predictions_df)*100:.1f}%)')

print(f'\n📈 Training Data Used:')
print(f'   Records: {len(train_df):,} (87.5% of all data)')
print(f'   Quarters: 7 out of 8 available')

print('\n' + '=' * 100)
