import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def preprocess(csv_path="data/women_safety_dataset.csv"):
    """Load, clean, encode, and scale the dataset."""
    df = pd.read_csv(csv_path)

    # Remove duplicates
    df = df.drop_duplicates()

    # Check missing values
    print("Missing values:\n", df.isnull().sum())

    # One-hot encoding for location
    df = pd.get_dummies(df, columns=["location"], drop_first=True)

    # Features and target
    X = df.drop("safe", axis=1)
    y = df["safe"]

    # Feature scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    print("\nPreprocessing Completed Successfully")
    print("\nProcessed Data:\n", X_scaled.head())

    return X_train, X_test, y_train, y_test, scaler

if __name__ == "__main__":
    preprocess()
