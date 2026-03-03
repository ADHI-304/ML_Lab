import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

df = pd.DataFrame({
    'Age': [25, 30, np.nan, 35],
    'Salary': [50000, 60000, 55000, np.nan],
    'City': ['NY', 'SF', 'NY', 'SF'],
    'Purchased': ['No', 'Yes', 'No', 'Yes']
})

df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Salary'] = df['Salary'].fillna(df['Salary'].median())

df = pd.get_dummies(df, columns=['City'], drop_first=True, dtype=int)

le = LabelEncoder()
df['Purchased'] = le.fit_transform(df['Purchased'])

scaler = StandardScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])

print(df)
