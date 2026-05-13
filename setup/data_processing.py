
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


df = pd.read_csv(r'data/creditcard.csv')



scaler = StandardScaler()

df['Amount'] = scaler.fit_transform(df[['Amount']])
df['Time']   = scaler.fit_transform(df[['Time']])

print("Amount and Time normalized ✓")

# --- Step 2.2: Separate Features and Target ---
X = df.drop('Class', axis=1)   # All columns except Class
y = df['Class']                 # Target column (0 = legit, 1 = fraud)

print("\nFeatures shape:", X.shape)
print("Target shape  :", y.shape)

# --- Step 2.3: Train-Test Split ---
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y        # keeps same fraud ratio in both splits
)

print("\nTrain size:", X_train.shape)
print("Test size :", X_test.shape)

print("\nTrain fraud count:", y_train.sum())
print("Test  fraud count:", y_test.sum())

print("\nPreprocessing Done ✓")