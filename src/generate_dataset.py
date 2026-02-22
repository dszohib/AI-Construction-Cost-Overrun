import os
import numpy as np
import pandas as pd

def generate_data(n_samples=1000):

    records = []

    for _ in range(n_samples):

        project_size = np.random.uniform(1000, 50000)  # sqm
        estimated_cost = np.random.uniform(1e6, 5e7)
        contractor_experience = np.random.uniform(1, 20)  # years
        weather_risk = np.random.uniform(0, 1)
        material_price_index = np.random.uniform(0.8, 1.5)

        cost_overrun = (
            estimated_cost * (
                0.05 +
                0.3 * weather_risk +
                0.2 * (1 / contractor_experience) +
                0.1 * (material_price_index - 1)
            )
        )

        delay_risk = 1 if (weather_risk > 0.6 or contractor_experience < 5) else 0

        records.append([
            project_size,
            estimated_cost,
            contractor_experience,
            weather_risk,
            material_price_index,
            cost_overrun,
            delay_risk
        ])

    columns = [
        "project_size",
        "estimated_cost",
        "contractor_experience",
        "weather_risk",
        "material_price_index",
        "cost_overrun",
        "delay_risk"
    ]

    return pd.DataFrame(records, columns=columns)


if __name__ == "__main__":

    os.makedirs("data", exist_ok=True)

    df = generate_data()
    df.to_csv("data/construction_dataset.csv", index=False)

    print("Dataset generated successfully.")