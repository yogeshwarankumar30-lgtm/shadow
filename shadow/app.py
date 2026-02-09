import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="ShadowMind+", layout="wide")

st.title("🧠 ShadowMind+ Dashboard")
st.subheader("Early Detection of Silent Distress, Digital Risk & Mental Fatigue")

# ================= LOAD DATA =================
data = pd.read_csv("shadowmind_data.csv")

features = [
    "response_delay_min",
    "activity_gap_hours",
    "task_skips",
    "late_night_activity",
    "error_rate",
    "login_frequency"
]

X = data[features]

# ================= ML MODEL =================
model = IsolationForest(contamination=0.2, random_state=42)
data["anomaly"] = model.fit_predict(X)
data["risk_level"] = data["anomaly"].apply(
    lambda x: "High Risk" if x == -1 else "Normal"
)

# ================= SCORES =================
data["shadow_score"] = (
    data["response_delay_min"] * 0.25 +
    data["activity_gap_hours"] * 0.35 +
    data["task_skips"] * 4 +
    data["late_night_activity"] * 12 +
    data["error_rate"] * 60
)

data["wellbeing_index"] = 100 - (
    data["activity_gap_hours"] * 1.8 +
    data["task_skips"] * 4.5 +
    data["late_night_activity"] * 14 +
    data["error_rate"] * 45
)

# ================= HUMAN BUG TRACKER =================
def detect_bug(row):
    if row["activity_gap_hours"] > 72:
        return "Silent Withdrawal Bug"
    elif row["error_rate"] > 0.5:
        return "Cognitive Overload Bug"
    elif row["task_skips"] > 7:
        return "Motivation Deadlock Bug"
    else:
        return "Normal"

data["human_bug"] = data.apply(detect_bug, axis=1)

# ================= EXISTING USER =================
st.divider()
st.subheader("📊 Existing User Analysis")

user_id = st.selectbox("Select User ID", data["user_id"])
user = data[data["user_id"] == user_id].iloc[0]

c1, c2, c3 = st.columns(3)
c1.metric("Shadow Score", round(user["shadow_score"], 2))
c2.metric("Wellbeing Index", round(user["wellbeing_index"], 2))
c3.metric("Risk Level", user["risk_level"])

st.write("🧩 Human Bug:", user["human_bug"])

# ================= ADD NEW USER =================
st.divider()
st.subheader("➕ Add New User / Patient")

with st.form("new_user_form"):
    response_delay = st.number_input("Response Delay (minutes)", 0, 500, 30)
    activity_gap = st.number_input("Activity Gap (hours)", 0, 100, 5)
    task_skips = st.number_input("Task Skips", 0, 20, 1)
    late_night = st.selectbox("Late Night Activity", [0, 1])
    error_rate = st.slider("Error Rate", 0.0, 1.0, 0.1)
    login_freq = st.number_input("Login Frequency", 0, 15, 5)
    submitted = st.form_submit_button("Analyze New User")

if submitted:
    new_user = pd.DataFrame([[
        response_delay, activity_gap, task_skips,
        late_night, error_rate, login_freq
    ]], columns=features)

    anomaly = model.predict(new_user)[0]
    risk = "High Risk" if anomaly == -1 else "Normal"

    shadow_score = (
        response_delay * 0.25 +
        activity_gap * 0.35 +
        task_skips * 4 +
        late_night * 12 +
        error_rate * 60
    )

    wellbeing = 100 - (
        activity_gap * 1.8 +
        task_skips * 4.5 +
        late_night * 14 +
        error_rate * 45
    )

    if activity_gap > 72:
        bug = "Silent Withdrawal Bug"
    elif error_rate > 0.5:
        bug = "Cognitive Overload Bug"
    elif task_skips > 7:
        bug = "Motivation Deadlock Bug"
    else:
        bug = "Normal"

    st.success("✅ New User Analysis Complete")

    nc1, nc2, nc3 = st.columns(3)
    nc1.metric("Risk Level", risk)
    nc2.metric("Shadow Score", round(shadow_score, 2))
    nc3.metric("Wellbeing Index", round(wellbeing, 2))
    st.write("🧩 Human Bug:", bug)

# ================= ADVANCED FEATURES =================
st.divider()
st.subheader("🧠 Advanced Intelligence Panel")

# 1️⃣ Sudden Change Detector
st.markdown("### ⚡ Sudden Change Detector")
previous_score = st.number_input(
    "Previous Shadow Score (Yesterday)", 0.0, 300.0, 40.0
)
if user["shadow_score"] - previous_score > 30:
    st.error("⚠ Sudden Distress Detected")
else:
    st.success("✅ No Sudden Risk Spike")

# 2️⃣ Recovery Detection
st.markdown("### 🌱 Recovery Detection")
past_scores = st.multiselect(
    "Past Shadow Scores", [20, 40, 60, 80, 100], default=[80, 60, 40]
)
if len(past_scores) >= 2 and past_scores[-1] < past_scores[0]:
    st.success("✅ Recovery Trend Detected")
else:
    st.warning("⚠ Recovery Not Yet Clear")

# 3️⃣ Scenario Simulator
st.divider()
st.subheader("🎛 Scenario Simulator (What-if Analysis)")
sim_delay = st.slider("Response Delay", 0, 500, 60)
sim_gap = st.slider("Activity Gap", 0, 100, 10)
sim_error = st.slider("Error Rate", 0.0, 1.0, 0.2)

sim_score = sim_delay * 0.25 + sim_gap * 0.35 + sim_error * 60
if sim_score > 100:
    st.error(f"🔴 Simulated High Risk (Score: {round(sim_score,2)})")
else:
    st.success(f"🟢 Simulated Safe Zone (Score: {round(sim_score,2)})")

# 4️⃣ Explainable AI
st.divider()
st.subheader("🔍 Explainable AI")
reasons = []
if user["activity_gap_hours"] > 24:
    reasons.append("Long inactivity gap")
if user["error_rate"] > 0.3:
    reasons.append("High error rate")
if user["late_night_activity"] == 1:
    reasons.append("Frequent late-night activity")
if user["task_skips"] > 4:
    reasons.append("Many skipped tasks")

if reasons:
    for r in reasons:
        st.write("•", r)
else:
    st.write("• No major risk factors")

# 5️⃣ Recommendation Engine
st.divider()
st.subheader("💡 AI Recommendations")

if user["risk_level"] == "High Risk":
    st.warning("Recommended Actions:")
    if user["activity_gap_hours"] > 24:
        st.write("• Encourage regular check-ins")
    if user["late_night_activity"] == 1:
        st.write("• Reduce late-night workload")
    if user["error_rate"] > 0.3:
        st.write("• Assign lighter tasks")
    st.write("• Suggest short recovery breaks")
else:
    st.success("No immediate action required")

st.caption("⚠️ ShadowMind+ does NOT diagnose mental illness. It provides early behavioral risk awareness only.")
