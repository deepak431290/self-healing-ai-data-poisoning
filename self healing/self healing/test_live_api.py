import requests
import numpy as np
import pandas as pd

# Load clean rows to simulate an incoming batch from a client app
X_sample = pd.read_csv("data/X_train_clean.csv").iloc[:150]
y_sample = pd.read_csv("data/y_train_clean.csv")["target"].iloc[:150].copy()

# Simulate an attacker corrupting 80% of this incoming batch
np.random.seed(42)
corrupt_idx = np.random.choice(y_sample.index, size=120, replace=False)
y_sample.loc[corrupt_idx] = 1 - y_sample.loc[corrupt_idx]

payload = {
    "features": X_sample.values.tolist(),
    "labels": y_sample.tolist()
}

url = "http://localhost" + ":8000/ingest-and-heal"
response = requests.post(url, json=payload)
print("API Response:")
print(response.json())
