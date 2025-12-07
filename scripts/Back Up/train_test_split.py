import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load your preprocessed dataset
df = pd.read_csv('data/processed_data.csv')

# Sort by Customer_Key and time (YearID, QuarterName) to ensure chronological order
# df = df.sort_values(['Customer_Key', 'YearID', 'QuarterName'])

# Strategy: Use earlier quarters (YearID=0, Q1-Q4 + YearID=1, Q1-Q2) for training
# and later quarters (YearID=1, Q3-Q4) for testing

# Create a time-based split column
quarter_mapping = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
df['quarter_num'] = df['QuarterName'].map(quarter_mapping)
df['time_index'] = df['YearID'] * 4 + df['quarter_num']

# Define split point: train on quarters 1-6, test on quarters 7-8
train_df = df[df['time_index'] <= 6].copy()
test_df = df[df['time_index'] > 6].copy()

# Separate features (X) and target (y)
feature_cols = ['Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                'Q-1 Visits', 'Q-2 Visits',
                'Age', 'Distance_From_Prop', 'PD_Program']

X_train = train_df[feature_cols]
y_train = train_df['ActualTheo']

X_test = test_df[feature_cols]
y_test = test_df['ActualTheo']

# Verify split
print(f"Training set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")
print(f"\nTrain quarters: {sorted(train_df['time_index'].unique())}")
print(f"Test quarters: {sorted(test_df['time_index'].unique())}")

# Save splits for reproducibility
X_train.to_csv('data/X_train.csv', index=False)
y_train.to_csv('data/y_train.csv', index=False)
X_test.to_csv('data/X_test.csv', index=False)
y_test.to_csv('data/y_test.csv', index=False)

print("\n✅ Train/test split complete and saved!")

