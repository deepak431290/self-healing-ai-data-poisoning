# 🛡️ Self-Healing AI Against Data Poisoning Attacks

An automated machine learning defense pipeline and interactive dashboard that simulates adversarial data poisoning attacks, detects anomalous training samples without human intervention, quarantines corrupted data, and restores model accuracy.

---

## 📌 Project Overview

Machine learning models trained on continuous or crowdsourced data are vulnerable to **Data Poisoning Attacks**, where adversaries inject manipulated data to degrade accuracy or plant hidden backdoors. 

This project implements a **4-Stage Closed-Loop Immune System** using Python and Scikit-Learn:
1. **Healthy Baseline Checkpoint:** Trains a clean Random Forest classifier (`96.49%` accuracy) and saves a verified fallback state.
2. **Adversarial Attack Simulator:** Simulates **Label Flipping**, **Feature Noise Injection**, and **Backdoor Trigger Attacks**.
3. **Automated Detection Engine:** Monitors validation accuracy drops (`> 5%` threshold) and scans training data using **Stratified K-Fold Out-of-Fold Probability Consensus** and **Isolation Forest** anomaly detection.
4. **Quarantine & Self-Healing:** Isolates flagged rows into quarantine, rolls back corrupted weights, retrains on sanitized data, and restores model performance (`~93.86%` recovery even under a 30% poisoning rate).

---

## 🏗️ System Architecture

```text
[ Clean Dataset ] ──▶ [ 1. Baseline Model (96.49%) ] ──▶ Saved Healthy Checkpoint
                                                                   │
[ Poisoned Data ] ──▶ [ 2. Damaged Model (86.84%) ] ──▶ Accuracy Drop > 5% (ALERT)
                                                                   │
                                                                   ▼
[ Healed Model (93.86%) ] ◀── [ 4. Retrain & Verify ] ◀── [ 3. Hybrid Sanitization ]
                                                           (Out-of-Fold + Isolation Forest)
```

---

## 📂 Repository Structure

```text
self-healing-ai-data-poisoning/
├── data/                  # Clean, poisoned, and quarantined CSV datasets
├── models/                # Saved healthy and restored model checkpoints (.pkl)
├── 1_baseline.py          # Trains and saves the initial healthy Random Forest model
├── 2_poison_attack.py     # Simulates a 30% label-flipping attack and logs degradation
├── 3_self_heal.py         # Runs automated detection, quarantine, and model recovery
├── app.py                 # Interactive Streamlit dashboard with 3 attack simulations
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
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

### 3. Run the Command-Line Pipeline
```bash
python 1_baseline.py
python 2_poison_attack.py
python 3_self_heal.py
```

### 4. Launch the Interactive Dashboard
```bash
python -m streamlit run app.py
```

---

## 🧪 Key Results (Breast Cancer Wisconsin Dataset)

| Stage | Dataset Condition | Accuracy | Status |
| :--- | :--- | :---: | :--- |
| **1. Baseline Model** | 100% Clean Training Data | **96.49%** | Healthy Checkpoint |
| **2. Under Attack** | 30% Label Flipping Poison | **86.84%** | 🚨 Alert Triggered (-9.65%) |
| **3. Self-Healed** | Post-Quarantine Sanitization | **93.86%** | ✅ Recovered (+7.02%) |

---

## 🛠️ Tech Stack
* **Language:** Python 3
* **Machine Learning:** Scikit-Learn (Random Forest, Isolation Forest, Stratified K-Fold)
* **Data Processing:** Pandas, NumPy, Joblib
* **Interactive UI:** Streamlit
