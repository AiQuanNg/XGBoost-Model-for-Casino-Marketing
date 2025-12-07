import pandas as pd
df = pd.read_csv('data/clean_data.csv')
print(df.shape)
df.head()

df_selected = df[['Customer_Key', 'QuarterName', 'YearID', 'Q-1 Theo', 'Q-2 Theo', 'Q-3 Theo',
                  'Q-1 Visits', 'Q-2 Visits', 'Age', 'HostedProperty', 'Distance_From_Prop', 'PD Program', 'ActualTheo']]

# Convert 'PD Program' to numeric dummy variable
# Handles both boolean and string representations
df_selected.loc[:, 'PD_Program'] = df_selected['PD Program'].astype(int)

# Drop the original 'PD Program' column
df_selected = df_selected.drop(columns=['PD Program'])

# Preview the cleaned data (first 5 rows)
print(df_selected.head())

# Optionally, save the cleaned data for future steps
df_selected.to_csv('processed_data.csv', index=False)