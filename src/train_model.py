import os
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from preprocess import load_data


if __name__ == "__main__":

    os.makedirs("models", exist_ok=True)

    X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test, scaler = load_data(
        "data/construction_dataset.csv"
    )

    reg = RandomForestRegressor(n_estimators=200, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, random_state=42)

    reg.fit(X_train, y_reg_train)
    clf.fit(X_train, y_class_train)

    joblib.dump(reg, "models/cost_overrun_model.pkl")
    joblib.dump(clf, "models/delay_risk_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("Models trained and saved successfully.")