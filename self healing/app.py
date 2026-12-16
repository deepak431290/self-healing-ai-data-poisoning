import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Self-Healing AI Defense", layout="wide")

st.title("🛡️ Self-Healing AI Against Data Poisoning Attacks")
st.write("Simulate multiple adversarial poisoning attacks and watch the automated immune system detect, quarantine, and heal the model.")

# Load & split data
@st.cache_data
def get_data():
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target, name="target")
    return train_test_split(X, y, test_size=0.2, random_state=42)

X_train, X_test, y_train, y_test = get_data()

# Sidebar controls
st.sidebar.header("⚙️ Attack & Defense Controls")
attack_type = st.sidebar.selectbox(
    "Select Poisoning Attack Type",
    [
        "1. Label Flipping Attack",
        "2. Feature Noise Injection",
        "3. Backdoor Trigger Attack"
    ]
)

poison_rate = st.sidebar.slider("Poisoning Rate (% of training data)", 5, 50, 30, step=5) / 100.0
confidence_thresh = st.sidebar.slider("Label Confidence Threshold", 0.20, 0.50, 0.35, step=0.05)

# 1. Baseline Healthy Model
healthy_model = RandomForestClassifier(n_estimators=100, random_state=42)
healthy_model.fit(X_train, y_train)
baseline_acc = accuracy_score(y_test, healthy_model.predict(X_test))

# 2. Apply Selected Poisoning Attack
np.random.seed(42)
X_train_poisoned = X_train.copy()
y_train_poisoned = y_train.copy()
X_test_eval = X_test.copy()

num_poison = int(len(y_train) * poison_rate)
poison_indices = np.random.choice(y_train.index, size=num_poison, replace=False)

if attack_type == "1. Label Flipping Attack":
    # Flip target labels (0 -> 1, 1 -> 0)
    y_train_poisoned.loc[poison_indices] = 1 - y_train_poisoned.loc[poison_indices]
    attack_desc = f"Flipped target labels on **{num_poison}** rows ({poison_rate*100:.0f}%)."

elif attack_type == "2. Feature Noise Injection":
    # Inject extreme Gaussian noise into input features and corrupt labels
    feature_stds = X_train.std()
    noise = np.random.normal(loc=0.0, scale=4.0, size=(num_poison, X_train.shape[1])) * feature_stds.values
    X_train_poisoned.loc[poison_indices] = X_train_poisoned.loc[poison_indices] + noise
    y_train_poisoned.loc[poison_indices] = 1 - y_train_poisoned.loc[poison_indices]
    attack_desc = f"Injected severe Gaussian feature noise + label corruption into **{num_poison}** rows."

elif attack_type == "3. Backdoor Trigger Attack":
    # Plant a secret trigger pattern in the top 3 features and force target class = 1
    trigger_cols = X_train.columns[:3]
    trigger_values = X_train[trigger_cols].max() * 1.8
    X_train_poisoned.loc[poison_indices, trigger_cols] = trigger_values.values
    y_train_poisoned.loc[poison_indices] = 1
    
    # Also activate the backdoor trigger on class 0 test samples to measure vulnerability
    class_0_test = y_test == 0
    X_test_eval.loc[class_0_test, trigger_cols] = trigger_values.values
    attack_desc = f"Planted a hidden 3-feature backdoor trigger forcing Class 1 on **{num_poison}** rows (and tested trigger activation on test data)."

# Train damaged model on poisoned dataset
damaged_model = RandomForestClassifier(n_estimators=100, random_state=42)
damaged_model.fit(X_train_poisoned, y_train_poisoned)
damaged_acc = accuracy_score(y_test, damaged_model.predict(X_test_eval))

st.info(f"**Active Scenario:** {attack_desc}")

# Display Top Metrics
col1, col2, col3 = st.columns(3)
col1.metric("1. Healthy Baseline Accuracy", f"{baseline_acc * 100:.2f}%")
col2.metric(
    "2. Damaged Model Accuracy",
    f"{damaged_acc * 100:.2f}%",
    delta=f"{(damaged_acc - baseline_acc) * 100:.2f}%"
)

# 3. Automated Detection & Self-Healing Trigger
drop = baseline_acc - damaged_acc
st.divider()

if drop > 0.05:
    st.error(f"🚨 ALERT: Accuracy dropped by {drop * 100:.2f}%! Data poisoning detected.")
    
    if st.button("🩺 Trigger Automated Self-Healing", type="primary"):
        with st.spinner("Running Hybrid Immune Defense (Out-of-Fold Label Check + Isolation Forest Outlier Scan)..."):
            # Defense A: Out-of-Fold Probability Check (catches flipped/misleading labels)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            detector = RandomForestClassifier(n_estimators=100, random_state=42)
            pred_probs = cross_val_predict(detector, X_train_poisoned, y_train_poisoned, cv=cv, method="predict_proba")
            given_label_prob = pred_probs[np.arange(len(y_train_poisoned)), y_train_poisoned]
            label_suspect_mask = given_label_prob < confidence_thresh

            # Defense B: Isolation Forest (catches feature noise & backdoor triggers)
            iso_forest = IsolationForest(contamination=max(0.05, poison_rate * 0.8), random_state=42)
            outlier_preds = iso_forest.fit_predict(X_train_poisoned)
            feature_suspect_mask = (outlier_preds == -1)

            # Combine masks based on attack nature
            if attack_type == "1. Label Flipping Attack":
                total_suspect_mask = label_suspect_mask
            elif attack_type == "2. Feature Noise Injection":
                total_suspect_mask = feature_suspect_mask | label_suspect_mask
            else:
                # For backdoor triggers, Isolation Forest catches the anomalous trigger pattern
                total_suspect_mask = feature_suspect_mask

            clean_mask = ~total_suspect_mask
            X_healed = X_train_poisoned[clean_mask]
            y_healed = y_train_poisoned[clean_mask]

            # Retrain healed model on sanitized data
            healed_model = RandomForestClassifier(n_estimators=100, random_state=42)
            healed_model.fit(X_healed, y_healed)
            healed_acc = accuracy_score(y_test, healed_model.predict(X_test_eval))

        col3.metric(
            "3. Healed Model Accuracy",
            f"{healed_acc * 100:.2f}%",
            delta=f"+{(healed_acc - damaged_acc) * 100:.2f}% recovered"
        )
        st.success(f"✅ Recovery Complete! Quarantined **{total_suspect_mask.sum()}** anomalous rows out of **{num_poison}** poisoned samples.")

        # Fixed Visual Bar Chart
        chart_data = pd.DataFrame({
            "Stage": ["1. Healthy Baseline", "2. Under Attack", "3. Self-Healed"],
            "Accuracy (%)": [round(baseline_acc * 100, 2), round(damaged_acc * 100, 2), round(healed_acc * 100, 2)]
        })
        st.subheader("📊 Model Accuracy Comparison")
        st.bar_chart(chart_data, x="Stage", y="Accuracy (%)")
else:
    col3.metric("3. System Status", "Healthy", delta="No healing needed")
    st.success("✅ Model health is within normal parameters. Try increasing the Poisoning Rate slider on the left!")
