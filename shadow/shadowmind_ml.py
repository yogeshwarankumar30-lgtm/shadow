import pandas as pd
from sklearn.ensemble import IsolationForest

# Load dataset
data = pd.read_csv(r"C:\\Users\\Hp\\OneDrive\\Gambar\\Desktop\\shadow\\shadowmind_data.csv")

# Features used for ML
features = [
    "response_delay_min",
    "activity_gap_hours",
    "task_skips",
    "late_night_activity",
    "error_rate",
    "login_frequency"
]

X = data[features]

# Train Isolation Forest (Unsupervised ML)
model = IsolationForest(
    n_estimators=150,
    contamination=0.2,
    random_state=42
)

data["anomaly"] = model.fit_predict(X)

# Convert ML output to human-readable risk
data["risk_level"] = data["anomaly"].apply(
    lambda x: "High Risk" if x == -1 else "Normal"
)

# Shadow Score (Risk Intensity)
data["shadow_score"] = (
    data["response_delay_min"] * 0.25 +
    data["activity_gap_hours"] * 0.35 +
    data["task_skips"] * 4 +
    data["late_night_activity"] * 12 +
    data["error_rate"] * 60
)

# Mental Wellbeing Index (Lower = worse)
data["wellbeing_index"] = 100 - (
    data["activity_gap_hours"] * 1.8 +
    data["task_skips"] * 4.5 +
    data["late_night_activity"] * 14 +
    data["error_rate"] * 45
)

# Human Bug Tracker (Explainability)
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

# Show sample results
print("\n🔍 SAMPLE OUTPUT (First 10 Users)\n")
print(data[[
    "user_id",
    "risk_level",
    "shadow_score",
    "wellbeing_index",
    "human_bug"
]].head(10))

print("\n📊 Risk Summary\n")
print(data["risk_level"].value_counts())
