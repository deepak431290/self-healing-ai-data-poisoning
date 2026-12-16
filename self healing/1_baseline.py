import os
import joblib
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Create folders automatically if they don't exist
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 2. Load the built-in dataset
dataset = load_breast_cancer()
X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
y = pd.Series(dataset.target, name="target")

# 3. Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Save clean datasets for the next scripts to use
X_train.to_csv("data/X_train_clean.csv", index=False)
y_train.to_csv("data/y_train_clean.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

# 4. Train the healthy baseline model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate and save the healthy checkpoint
predictions = model.predict(X_test)
baseline_accuracy = accuracy_score(y_test, predictions)

joblib.dump(model, "models/model_healthy.pkl")

print("=== PHASE 1: HEALTHY BASELINE ===")
print(f"Training samples: {len(X_train)}")
print(f"Healthy Model Accuracy: {baseline_accuracy * 100:.2f}%")
print("Saved healthy model to 'models/model_healthy.pkl'")
