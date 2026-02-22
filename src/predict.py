import joblib


def predict_project(features):

    reg = joblib.load("models/cost_overrun_model.pkl")
    clf = joblib.load("models/delay_risk_model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    features_scaled = scaler.transform([features])

    cost_prediction = reg.predict(features_scaled)[0]
    delay_prediction = clf.predict(features_scaled)[0]

    return cost_prediction, delay_prediction


if __name__ == "__main__":

    sample_project = [
        20000,     # project_size
        15000000,  # estimated_cost
        8,         # contractor_experience
        0.5,       # weather_risk
        1.1        # material_price_index
    ]

    cost, delay = predict_project(sample_project)

    print("Predicted Cost Overrun:", cost)
    print("Delay Risk:", bool(delay))