# 🛡️ SheSafe Analytics

A machine learning project that predicts the **safety of locations for women** based on environmental and contextual factors — built using data from 10 areas across Delhi.

---

## 📌 Problem Statement

Women's safety in public spaces is a critical concern. This project uses a synthetic dataset modelling real-world risk factors to classify whether a location is **safe (1)** or **unsafe (0)** at any given time.

---

## 📂 Project Structure

```
SheSafe_Analytics/
├── data/
│   ├── generate_dataset.py   # Generates the synthetic dataset
│   └── preprocess.py         # Cleaning, encoding, scaling, train-test split
├── models/
│   └── train.py              # Trains Decision Tree, Random Forest, SVM
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Features Used

| Feature          | Description                                      |
|------------------|--------------------------------------------------|
| `location`       | Area in Delhi (one-hot encoded)                  |
| `crowd_density`  | 1 = Low, 2 = Medium, 3 = High                    |
| `time`           | Hour of day (0–23)                               |
| `lighting`       | 0 = Poor, 1 = Good                               |
| `police_distance`| Distance to nearest police station (km)          |
| `crime_rate`     | Historical crime rate (1–10 scale)               |
| `transport`      | 0 = No public transport nearby, 1 = Available    |
| `area_type`      | 0 = Residential, 1 = Commercial                  |

**Target:** `safe` — 1 (safe) or 0 (unsafe)

---

## ⚙️ Risk Score Logic

Each data point is assigned a risk score based on:
- High crime rate → +2 or +3
- Poor lighting → +2
- Police station far (>3 km) → +2
- Late night / early morning (10 PM – 5 AM) → +3
- Low crowd density → +2
- No transport → +1
- High-risk area (Chandni Chowk / Karol Bagh) → +2

A location is classified **unsafe** if `risk_score > 4`.

---

## 📊 Model Results

| Model           | Accuracy |
|-----------------|----------|
| Random Forest   | **93.8%** |
| Decision Tree   | 92.2%    |
| SVM (RBF)       | 85.8%    |

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/your-username/SheSafe_Analytics.git
cd SheSafe_Analytics
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python data/generate_dataset.py
```

### 4. Train the models
```bash
python models/train.py
```

---

## 🗺️ Locations Covered

Delhi areas: Saket, Dwarka, Rohini, Karol Bagh, Lajpat Nagar, Connaught Place, Janakpuri, Pitampura, Chandni Chowk, Hauz Khas

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).
