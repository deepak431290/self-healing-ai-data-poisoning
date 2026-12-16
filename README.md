# 🛡️ Self-Healing AI Against Data Poisoning Attacks

An automated, production-ready machine learning security pipeline and interactive dashboard that detects adversarial data poisoning attacks, quarantines corrupted records without human intervention, and restores model accuracy in real time.

---

## 📌 Project Overview

Machine learning models deployed in critical domains—such as fraud detection, medical diagnostics, and network security—are vulnerable to **Data Poisoning Attacks**, where adversaries inject flipped labels, noisy features, or hidden backdoor triggers into training pipelines.

This project implements a **4-Stage Closed-Loop Immune System** using Python, Scikit-Learn, Streamlit, and FastAPI:
1. **Healthy Baseline Checkpoint:** Trains a clean Random Forest classifier (`96.49%` accuracy) and saves a verified fallback state.
2. **Multi-Vector Attack Simulator:** Simulates **Label Flipping**, **Feature Noise Injection**, and **Backdoor Trigger Attacks** across built-in or user-uploaded datasets.
3. **Hybrid Automated Detection Engine:** Monitors validation accuracy drops (`> 5%` threshold) and scans data using **Stratified K-Fold Out-of-Fold Probability Consensus** and **Isolation Forest** anomaly detection.
4. **Quarantine, Self-Healing & Audit Logging:** Isolates flagged rows into quarantine, retrains on sanitized data (`~93.86%` recovery under a 30% attack), exports downloadable CSVs, and logs security events via a live REST API.

---

## ✨ Key Features

* **Interactive Streamlit Dashboard (`app.py`):** Adjust poisoning rates and confidence thresholds live, visualize accuracy drops/recoveries via bar charts, and download quarantined anomalies or cleaned datasets.
* **Custom Real-World CSV Support (`sample_datasets/`):** Upload any binary classification CSV—including ready-to-test datasets for **Credit Card Fraud**, **Diabetes Screening**, and **Network Intrusion Detection**.
* **Production REST API Microservice (`api.py`):** FastAPI endpoint (`POST /ingest-and-heal`) that accepts incoming production training batches over HTTP, triggers self-healing automatically, and records compliance events in `data/security_audit_log.csv`.

---

## 🏗️ System Architecture

```text
[ Clean / Custom CSV Data ] ──▶ [ 1. Healthy Baseline (96.49%) ] ──▶ Saved Checkpoint
                                                                            │
[ Poisoned Batch / API ]    ──▶ [ 2. Damaged Model (86.84%) ]    ──▶ Accuracy Drop > 5% (ALERT)
                                                                            │
                                                                            ▼
[ Healed Model (93.86%) ]   ◀── [ 4. Retrain & Audit Log ]     ◀── [ 3. Hybrid Sanitization ]
                                                                    (Out-of-Fold + Isolation Forest)
```

---

## 📂 Repository Structure

```text
self-healing-ai-data-poisoning/
├── data/                         # Clean, poisoned, quarantined, and audit log CSVs
├── models/                       # Saved healthy and restored model checkpoints (.pkl)
├── sample_datasets/              # Ready-to-upload real-world domain CSV datasets
│   ├── credit_card_fraud.csv
│   ├── diabetes_screening.csv
│   └── network_intrusion.csv
├── 1_baseline.py                 # Trains and saves the initial healthy Random Forest model
├── 2_poison_attack.py            # Simulates a 30% label-flipping attack and logs degradation
├── 3_self_heal.py                # Runs CLI detection, quarantine, and model recovery
├── app.py                        # Interactive Streamlit UI with Custom CSV upload & export
├── api.py                        # FastAPI security microservice (/ingest-and-heal)
├── test_live_api.py              # Client script to simulate live poisoned API batches
├── create_datasets_folder.py     # Generates sample real-world domain CSVs
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com
cd self-healing-ai-data-poisoning
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Run the Core CLI Pipeline
```bash
python 1_baseline.py
python 2_poison_attack.py
python 3_self_heal.py
```

### 4. Launch the Interactive Dashboard (Streamlit)
```bash
python -m streamlit run app.py
```

### 5. Run the Production Security API (FastAPI)
*(Run separately from Streamlit on 8 GB RAM systems)*
```bash
python -m uvicorn api:app --reload
```
Open `http://localhost:8000/docs` in your browser to test the interactive Swagger API portal, or run `python test_live_api.py` in a second terminal.

---

## 🧪 Benchmark Results (Breast Cancer Diagnostic Dataset)

| Stage | Dataset Condition | Accuracy | Status |
| :--- | :--- | :---: | :--- |
| **1. Baseline Model** | 100% Clean Training Data | **96.49%** | Healthy Checkpoint |
| **2. Under Attack** | 30% Label Flipping Poison | **86.84%** | 🚨 Alert Triggered (-9.65%) |
| **3. Self-Healed** | Post-Quarantine Sanitization | **93.86%** | ✅ Recovered (+7.02%) |

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Machine Learning:** Scikit-Learn (Random Forest, Isolation Forest, Stratified K-Fold)
* **Backend & UI:** Streamlit, FastAPI, Uvicorn
* **Data Processing:** Pandas, NumPy, Joblib
