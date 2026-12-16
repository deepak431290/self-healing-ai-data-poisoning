import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

# Generate 600 realistic transactions with 8 numeric features
X, y = make_classification(
    n_samples=600,
    n_features=8,
    n_informative=6,
    n_redundant=1,
    n_classes=2,
    weights=[0.55, 0.45],
    flip_y=0.01,
    random_state=42
)

# Name columns like real banking transaction telemetry
columns = [
    "transaction_amount_scaled",
    "time_since_last_tx",
    "distance_from_home",
    "merchant_risk_score",
    "velocity_1h",
    "device_trust_index",
    "ip_reputation_score",
    "card_present_ratio"
]

df = pd.DataFrame(X, columns=columns)
df["is_fraud"] = y

df.to_csv("credit_card_fraud_sample.csv", index=False)
print("✅ Created 'credit_card_fraud_sample.csv' (600 rows, 9 columns) successfully!")
