from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data.preprocess import preprocess


def train_models():
    X_train, X_test, y_train, y_test, _ = preprocess()

    results = {}

    # ── Decision Tree ──────────────────────────────────────────────
    dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_pred = dt_model.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)
    results["Decision Tree"] = dt_acc
    print(f"\nDecision Tree Accuracy: {dt_acc:.3f}")
    print(classification_report(y_test, dt_pred))

    # ── Random Forest ──────────────────────────────────────────────
    rf_model = RandomForestClassifier(
        n_estimators=300, max_depth=20,
        min_samples_split=2, min_samples_leaf=1, random_state=42
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    results["Random Forest"] = rf_acc
    print(f"\nRandom Forest Accuracy: {rf_acc:.3f}")
    print(classification_report(y_test, rf_pred))

    # ── SVM ────────────────────────────────────────────────────────
    svm_model = SVC(kernel="rbf")
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_pred)
    results["SVM"] = svm_acc
    print(f"\nSVM Accuracy: {svm_acc:.3f}")
    print(classification_report(y_test, svm_pred))

    # ── Summary ────────────────────────────────────────────────────
    print("\n===== Model Comparison =====")
    for name, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"{name:<20} {acc:.3f}")

    return results


if __name__ == "__main__":
    train_models()
