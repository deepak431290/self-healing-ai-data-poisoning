import os
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score

app = FastAPI(title="Self-Healing AI Security API", version="1.0")

# Load baseline data & healthy model
X_train_base = pd.read_csv("data/X_train_clean.csv")
y_train_base = pd.read_csv("data/y_train_clean.csv")["target"]
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")["target"]
healthy_model = joblib.load("models/model_healthy.pkl")
BASELINE_ACC = accuracy_score(y_test, healthy_model.predict(X_test))

class IncomingBatch(BaseModel):
    features: List[List[float]]
    labels: List[int]

def log_security_event(status: str, total_rows: int, quarantined_rows: int, acc_before: float, acc_after: float):
    log_file = "data/security_audit_log.csv"
    entry = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "incoming_rows": total_rows,
        "quarantined_rows": quarantined_rows,
        "accuracy_before_heal": round(acc_before * 100, 2),
        "accuracy_after_heal": round(acc_after * 100, 2)
    }])
    header = not os.path.exists(log_file)
    entry.to_csv(log_file, mode="a", header=header, index=False)

@app.get("/")
def health_check():
    return {"status": "Active", "baseline_accuracy": round(BASELINE_ACC * 100, 2)}

@app.post("/ingest-and-heal")
def ingest_training_batch(batch: IncomingBatch):
    # 1. Combine existing clean data with new incoming production batch
    X_new = pd.DataFrame(batch.features, columns=X_train_base.columns)
    y_new = pd.Series(batch.labels)
    
    X_combined = pd.concat([X_train_base, X_new], ignore_index=True)
    y_combined = pd.concat([y_train_base, y_new], ignore_index=True)

    # 2. Test candidate model on combined data
    candidate_model = RandomForestClassifier(n_estimators=100, random_state=42)
    candidate_model.fit(X_combined, y_combined)
    candidate_acc = accuracy_score(y_test, candidate_model.predict(X_test))

    drop = BASELINE_ACC - candidate_acc

    # 3. Trigger Self-Healing if accuracy drops > 5%
    if drop > 0.05:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        detector = RandomForestClassifier(n_estimators=100, random_state=42)
        pred_probs = cross_val_predict(detector, X_combined, y_combined, cv=cv, method="predict_proba")
        label_suspect = pred_probs[np.arange(len(y_combined)), y_combined] < 0.35

        iso = IsolationForest(contamination=0.15, random_state=42)
        feature_suspect = (iso.fit_predict(X_combined) == -1)

        total_suspect = label_suspect | feature_suspect
        X_healed = X_combined[~total_suspect]
        y_healed = y_combined[~total_suspect]

        healed_model = RandomForestClassifier(n_estimators=100, random_state=42)
        healed_model.fit(X_healed, y_healed)
        healed_acc = accuracy_score(y_test, healed_model.predict(X_test))
        joblib.dump(healed_model, "models/model_healed.pkl")

        log_security_event("POISON_DETECTED_AND_HEALED", len(X_new), int(total_suspect.sum()), candidate_acc, healed_acc)

        return {
            "alert": "DATA POISONING DETECTED",
            "action": "Quarantined malicious samples and retrained model",
            "quarantined_count": int(total_suspect.sum()),
            "damaged_accuracy": f"{candidate_acc * 100:.2f}%",
            "healed_accuracy": f"{healed_acc * 100:.2f}%"
        }

    log_security_event("CLEAN_BATCH_ACCEPTED", len(X_new), 0, candidate_acc, candidate_acc)
    return {
        "alert": "NONE",
        "action": "Batch verified clean and accepted",
        "current_accuracy": f"{candidate_acc * 100:.2f}%"
    }
