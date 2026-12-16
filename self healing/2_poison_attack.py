import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load the clean datasets saved in Phase 1
X_train = pd.read_csv("data/X_train_clean.csv")
y_train = pd.read_csv("data/y_train_clean.csv")["target"]
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")["target"]

# 2. Simulate a Data Poisoning Attack (Flip 30% of the labels)
np.random.seed(42)
poison_rate = 0.30
num_poison = int(len(y_train) * poison_rate)

# Pick random rows to corrupt
poison_indices = np.random.choice(y_train.index, size=num_poison, replace=False)

# Create a poisoned copy of the labels (flip 0 -> 1 and 1 -> 0)
y_train_poisoned = y_train.copy()
y_train_poisoned.loc[poison_indices] = 1 - y_train_poisoned.loc[poison_indices]

# Save the poisoned labels for Phase 3 (Detection & Healing)
y_train_poisoned.to_csv("data/y_train_poisoned.csv", index=False)

# 3. Train a model on the poisoned data
poisoned_model = RandomForestClassifier(n_estimators=100, random_state=42)
poisoned_model.fit(X_train, y_train_poisoned)

# 4. Evaluate the damaged model
predictions = poisoned_model.predict(X_test)
poisoned_accuracy = accuracy_score(y_test, predictions)

print("=== PHASE 2: DATA POISONING ATTACK ===")
print(f"Injected poisoned labels into {num_poison} rows ({poison_rate * 100:.0f}% of training data).")
print(f"Damaged Model Accuracy: {poisoned_accuracy * 100:.2f}%")
print("Saved poisoned dataset to 'data/y_train_poisoned.csv'")
