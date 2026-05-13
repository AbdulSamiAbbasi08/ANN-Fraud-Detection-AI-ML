
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# --- Load & Preprocess (same as Step 2) ---
df = pd.read_csv(r'data/creditcard.csv')

scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])
df['Time']   = scaler.fit_transform(df[['Time']])

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Step 3.1: Apply SMOTE on Training Data ONLY ---
# Never apply SMOTE on test data
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# --- Step 3.2: Check Results ---
print("Before SMOTE:")
print(f"  Legit : {sum(y_train == 0)}")
print(f"  Fraud : {sum(y_train == 1)}")

print("\nAfter SMOTE:")
print(f"  Legit : {sum(y_train_sm == 0)}")
print(f"  Fraud : {sum(y_train_sm == 1)}")

# --- Step 3.3: Visualize Before vs After ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Before
sns.countplot(x=y_train, palette=['steelblue', 'crimson'], ax=axes[0])
axes[0].set_title('Before SMOTE')
axes[0].set_xlabel('Class')
axes[0].set_ylabel('Count')

# After
sns.countplot(x=y_train_sm, palette=['steelblue', 'crimson'], ax=axes[1])
axes[1].set_title('After SMOTE')
axes[1].set_xlabel('Class')
axes[1].set_ylabel('Count')

plt.tight_layout()
plt.savefig('plots/smote_comparison.png')
plt.show()
print("\nChart saved as plots/smote_comparison.png")
print("\nSMOTE Done ✓")