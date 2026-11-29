# 2_train_model.py
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CSV_PATH = "dataset/gestures.csv"
MODEL_OUT = "models/gesture_model.pkl"
TARGET_NAMES = ["lock_toggle", "git_add", "git_commit", "git_push", "neutral"]


def main():
    df = pd.read_csv(CSV_PATH)
    X = df.drop(columns=["label"]).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=TARGET_NAMES))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(clf, MODEL_OUT)
    print(f"Модель сохранена в {MODEL_OUT}")


if __name__ == "__main__":
    main()