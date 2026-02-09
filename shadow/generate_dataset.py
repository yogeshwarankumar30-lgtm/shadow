import pandas as pd
import random

rows = []

for user_id in range(1, 1001):

    # Decide user type
    user_type = random.choices(
        ["normal", "moderate", "high_risk"],
        weights=[0.5, 0.3, 0.2]
    )[0]

    if user_type == "normal":
        response_delay = random.randint(1, 15)
        activity_gap = random.randint(1, 3)
        task_skips = random.randint(0, 1)
        late_night = random.choice([0, 0, 1])
        error_rate = round(random.uniform(0.01, 0.07), 2)
        login_freq = random.randint(6, 10)

    elif user_type == "moderate":
        response_delay = random.randint(20, 80)
        activity_gap = random.randint(4, 12)
        task_skips = random.randint(2, 4)
        late_night = random.choice([0, 1])
        error_rate = round(random.uniform(0.08, 0.25), 2)
        login_freq = random.randint(3, 6)

    else:  # high risk
        response_delay = random.randint(100, 400)
        activity_gap = random.randint(24, 96)
        task_skips = random.randint(5, 10)
        late_night = 1
        error_rate = round(random.uniform(0.3, 0.7), 2)
        login_freq = random.randint(0, 2)

    rows.append([
        user_id,
        response_delay,
        activity_gap,
        task_skips,
        late_night,
        error_rate,
        login_freq
    ])

# Create DataFrame
df = pd.DataFrame(rows, columns=[
    "user_id",
    "response_delay_min",
    "activity_gap_hours",
    "task_skips",
    "late_night_activity",
    "error_rate",
    "login_frequency"
])

# Save CSV
df.to_csv("shadowmind_data.csv", index=False)

print("✅ Dataset generated: shadowmind_data.csv (1000 records)")

