import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Self-Healing AI Defense", layout="wide")

st.title("🛡️ Self-Healing AI Against Data Poisoning Attacks")
st.write("Upload your own real-world CSV dataset or use the built-in medical dataset to simulate data poisoning and watch the automated immune system detect, quarantine, and heal the model.")

# Sidebar: Data Source Selection
st.sidebar.header("📂 1. Dataset Configuration")
data_source = st.sidebar.radio(
    "Choose Dataset Source",
    ["Built-in Breast Cancer Dataset", "Upload Custom CSV"]
)

X_train, X_test, y_train, y_test = None, None, None, None
dataset_ready = False

if data_source == "Built-in Breast Cancer Dataset":
    dataset = load_breast_cancer()
    X = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target, name="target")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    dataset_ready = True

else:
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file (Binary Classification)", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file).dropna()
        st.sidebar.success(f"Loaded {df.shape[0]} rows × {df.shape[1]} columns")
        
        target_col = st.sidebar.selectbox("Select Target (Label) Column", df.columns, index=len(df.columns) - 1)
        
        # Keep numeric features and encode binary target
        feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        
        if len(feature_cols) < 2:
            st.error("⚠️ Your CSV needs at least 2 numeric feature columns besides the target column.")
        elif df[target_col].nunique() != 2:
            st.error(f"⚠️ Target column '{target_col}' must have exactly 2 unique classes for binary poisoning simulation (found {df[target_col].nunique()}).")
        else:
            X = df[feature_cols].reset_index(drop=True)
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(df[target_col]), name="target")
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            dataset_ready = True
    else:
        st.info("👈 Upload a CSV file in the left sidebar to begin (must contain numeric feature columns and a binary target column).")

# Proceed once dataset is loaded
if dataset_ready:
    st.sidebar.header("⚙️ 2. Attack & Defense Controls")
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
        y_train_poisoned.loc[poison_indices] = 1 - y_train_poisoned.loc[poison_indices]
        attack_desc = f"Flipped target labels on **{num_poison}** rows ({poison_rate*100:.0f}%)."

    elif attack_type == "2. Feature Noise Injection":
        feature_stds = X_train.std().replace(0, 1)
        noise = np.random.normal(loc=0.0, scale=4.0, size=(num_poison, X_train.shape[1])) * feature_stds.values
        X_train_poisoned.loc[poison_indices] = X_train_poisoned.loc[poison_indices] + noise
        y_train_poisoned.loc[poison_indices] = 1 - y_train_poisoned.loc[poison_indices]
        attack_desc = f"Injected severe Gaussian feature noise + label corruption into **{num_poison}** rows."

    elif attack_type == "3. Backdoor Trigger Attack":
        trigger_cols = X_train.columns[:min(3, len(X_train.columns))]
        trigger_values = X_train[trigger_cols].max() * 1.8
        X_train_poisoned.loc[poison_indices, trigger_cols] = trigger_values.values
        y_train_poisoned.loc[poison_indices] = 1
        
        class_0_test = y_test == 0
        X_test_eval.loc[class_0_test, trigger_cols] = trigger_values.values
        attack_desc = f"Planted a hidden backdoor trigger forcing Class 1 on **{num_poison}** rows."

    # Train damaged model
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

    # 3. Trigger Automated Self-Healing
    drop = baseline_acc - damaged_acc
    st.divider()

    if drop > 0.05:
        st.error(f"🚨 ALERT: Accuracy dropped by {drop * 100:.2f}%! Data poisoning detected.")
        
        if st.button("🩺 Trigger Automated Self-Healing", type="primary"):
            with st.spinner("Running Hybrid Immune Defense (Out-of-Fold Label Check + Isolation Forest Outlier Scan)..."):
                n_splits = min(5, max(2, int(y_train_poisoned.value_counts().min())))
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                detector = RandomForestClassifier(n_estimators=100, random_state=42)
                pred_probs = cross_val_predict(detector, X_train_poisoned, y_train_poisoned, cv=cv, method="predict_proba")
                given_label_prob = pred_probs[np.arange(len(y_train_poisoned)), y_train_poisoned]
                label_suspect_mask = given_label_prob < confidence_thresh

                iso_forest = IsolationForest(contamination=max(0.05, poison_rate * 0.8), random_state=42)
                feature_suspect_mask = (iso_forest.fit_predict(X_train_poisoned) == -1)

                if attack_type == "1. Label Flipping Attack":
                    total_suspect_mask = label_suspect_mask
                elif attack_type == "2. Feature Noise Injection":
                    total_suspect_mask = feature_suspect_mask | label_suspect_mask
                else:
                    total_suspect_mask = feature_suspect_mask

                clean_mask = ~total_suspect_mask
                X_healed = X_train_poisoned[clean_mask]
                y_healed = y_train_poisoned[clean_mask]

                healed_model = RandomForestClassifier(n_estimators=100, random_state=42)
                healed_model.fit(X_healed, y_healed)
                healed_acc = accuracy_score(y_test, healed_model.predict(X_test_eval))

            col3.metric(
                "3. Healed Model Accuracy",
                f"{healed_acc * 100:.2f}%",
                delta=f"+{(healed_acc - damaged_acc) * 100:.2f}% recovered"
            )
            st.success(f"✅ Recovery Complete! Quarantined **{total_suspect_mask.sum()}** anomalous rows out of **{num_poison}** poisoned samples.")

            # Visual Bar Chart
            chart_data = pd.DataFrame({
                "Stage": ["1. Healthy Baseline", "2. Under Attack", "3. Self-Healed"],
                "Accuracy (%)": [round(baseline_acc * 100, 2), round(damaged_acc * 100, 2), round(healed_acc * 100, 2)]
            })
            st.subheader("📊 Model Accuracy Comparison")
            st.bar_chart(chart_data, x="Stage", y="Accuracy (%)")

            # Export Options for Real-World Analysts
            quarantined_df = X_train_poisoned[total_suspect_mask].copy()
            quarantined_df["suspected_label"] = y_train_poisoned[total_suspect_mask]
            
            healed_df = X_healed.copy()
            healed_df["verified_label"] = y_healed

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "⬇️ Download Quarantined Rows (CSV)",
                data=quarantined_df.to_csv(index=False).encode("utf-8"),
                file_name="quarantined_anomalies.csv",
                mime="text/csv"
            )
            dl2.download_button(
                "⬇️ Download Sanitized Clean Dataset (CSV)",
                data=healed_df.to_csv(index=False).encode("utf-8"),
                file_name="healed_clean_dataset.csv",
                mime="text/csv"
            )
    else:
        col3.metric("3. System Status", "Healthy", delta="No healing needed")
        st.success("✅ Model health is within normal parameters. Try increasing the Poisoning Rate slider on the left!")
