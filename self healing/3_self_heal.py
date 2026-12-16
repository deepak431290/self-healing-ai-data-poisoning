import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score

# 1. Load the healthy baseline model, poisoned training data, and test data
healthy_model = joblib.load("models/model_healthy.pkl")
X_train = pd.read_csv("data/X_train_clean.csv")
y_train_poisoned = pd.read_csv("data/y_train_poisoned.csv")["target"]
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")["target"]

baseline_acc = accuracy_score(y_test, healthy_model.predict(X_test))

# 2. Check current model health on poisoned data
damaged_model = RandomForestClassifier(n_estimators=100, random_state=42)
damaged_model.fit(X_train, y_train_poisoned)
damaged_acc = accuracy_score(y_test, damaged_model.predict(X_test))

print("=== PHASE 3: SELF-HEALING SYSTEM ===")
print(f"Baseline Healthy Accuracy : {baseline_acc * 100:.2f}%")
print(f"Current Damaged Accuracy  : {damaged_acc * 100:.2f}%")

# 3. Trigger Alert if accuracy drops by more than 5%
drop = baseline_acc - damaged_acc
if drop > 0.05:
    print(f"\n[ALERT] Accuracy dropped by {drop * 100:.2f}%! Data poisoning detected.")
    print("[ACTION] Initiating automated data sanitization and self-healing...")

    # 4. Detection Module: Out-of-fold probability check
    # Finds rows where the label contradicts the consensus of surrounding data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    detector = RandomForestClassifier(n_estimators=100, random_state=42)
    pred_probs = cross_val_predict(
        detector, X_train, y_train_poisoned, cv=cv, method="predict_proba"
    )

    # Probability assigned to the given (potentially poisoned) label
    given_label_prob = pred_probs[np.arange(len(y_train_poisoned)), y_train_poisoned]

    # Flag rows where the model is < 35% confident in the given label (likely flipped)
    suspect_mask = given_label_prob < 0.35
    clean_mask = ~suspect_mask

    # 5. Quarantine suspicious rows
    X_quarantined = X_train[suspect_mask]
    X_quarantined.to_csv("data/quarantined_samples.csv", index=False)

    X_healed = X_train[clean_mask]
    y_healed = y_train_poisoned[clean_mask]

    print(f"[QUARANTINE] Flagged and removed {suspect_mask.sum()} suspicious rows.")

    # 6. Retrain & Verify healed model
    healed_model = RandomForestClassifier(n_estimators=100, random_state=42)
    healed_model.fit(X_healed, y_healed)
    healed_acc = accuracy_score(y_test, healed_model.predict(X_test))

    joblib.dump(healed_model, "models/model_healed.pkl")

    print(f"\n[RECOVERY COMPLETE] Healed Model Accuracy: {healed_acc * 100:.2f}%")
    print("Saved restored model to 'models/model_healed.pkl'")
else:
    print("\n[OK] Model health is normal. No healing required.")
