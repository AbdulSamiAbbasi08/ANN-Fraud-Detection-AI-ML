# ============================================================
# STEP 5 — Model Evaluation
# ANN Fraud Detection System
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)
from imblearn.over_sampling import SMOTE
import tensorflow as tf

# --- Load & Preprocess ---
df = pd.read_csv(r'data/creditcard.csv')

scaler = StandardScaler()
df['Amount'] = scaler.fit_transform(df[['Amount']])
df['Time']   = scaler.fit_transform(df[['Time']])

X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# --- Load Saved Model ---
model = tf.keras.models.load_model('model/fraud_ann_model.keras')
print("Model loaded ✓\n")

# --- Predict on Test Data ---
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

# ============================================================
# STEP 5.1 — Print Metrics
# ============================================================

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)

print("=" * 40)
print("        MODEL EVALUATION RESULTS")
print("=" * 40)
print(f"  Accuracy  : {acc  * 100:.2f}%")
print(f"  Precision : {prec * 100:.2f}%")
print(f"  Recall    : {rec  * 100:.2f}%")
print(f"  F1 Score  : {f1   * 100:.2f}%")
print("=" * 40)

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

# ============================================================
# STEP 5.2 — Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Legit', 'Fraud'],
            yticklabels=['Legit', 'Fraud'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('plots/confusion_matrix.png')
plt.show()
print("\nConfusion Matrix saved as plots/confusion_matrix.png")

# ============================================================
# STEP 5.3 — Explain Confusion Matrix
# ============================================================

tn, fp, fn, tp = cm.ravel()
print("\nConfusion Matrix Breakdown:")
print(f"  True Negatives  (Legit correctly identified) : {tn}")
print(f"  False Positives (Legit wrongly flagged)      : {fp}")
print(f"  False Negatives (Fraud missed)               : {fn}")
print(f"  True Positives  (Fraud correctly caught)     : {tp}")

print("\nEvaluation Done ✓")