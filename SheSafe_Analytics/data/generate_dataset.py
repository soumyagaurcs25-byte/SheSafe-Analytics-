import pandas as pd
import numpy as np

np.random.seed(42)

# Number of rows
n = 5000

# Locations
locations = [
    "Saket", "Dwarka", "Rohini", "Karol Bagh", "Lajpat Nagar",
    "Connaught Place", "Janakpuri", "Pitampura", "Chandni Chowk", "Hauz Khas"
]

# High-risk locations
high_risk_locations = ["Chandni Chowk", "Karol Bagh"]

data = []

for _ in range(n):
    location = np.random.choice(locations)
    crowd_density = np.random.randint(1, 4)
    time = np.random.randint(0, 24)
    lighting = np.random.choice([0, 1], p=[0.3, 0.7])
    police_distance = round(np.random.uniform(0.5, 5), 2)
    crime_rate = round(np.random.uniform(1, 10), 2)
    transport = np.random.choice([0, 1], p=[0.2, 0.8])
    area_type = np.random.choice([0, 1])

    risk_score = 0

    if crime_rate > 7:
        risk_score += 3
    elif crime_rate > 5:
        risk_score += 2

    if lighting == 0:
        risk_score += 2

    if police_distance > 3:
        risk_score += 2

    if time >= 22 or time <= 5:
        risk_score += 3

    if crowd_density == 1:
        risk_score += 2

    if transport == 0:
        risk_score += 1

    if location in high_risk_locations:
        risk_score += 2

    # Binary classification
    safe = 1 if risk_score <= 4 else 0

    # Small noise
    if np.random.rand() < 0.02:
        safe = 1 - safe

    data.append([
        location, crowd_density, time, lighting,
        police_distance, crime_rate, transport, area_type, safe
    ])

df = pd.DataFrame(data, columns=[
    "location", "crowd_density", "time", "lighting",
    "police_distance", "crime_rate", "transport", "area_type", "safe"
])

df.to_csv("data/women_safety_dataset.csv", index=False)
print(df.head())
print(df["safe"].value_counts())
