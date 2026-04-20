import numpy as np
import pandas as pd
import random

def generate_timeseries_dataset(file_name="tulsi_timeseries_dataset.csv",
                                n_steps=12000,
                                seed=42):

    np.random.seed(seed)
    random.seed(seed)

    data = []

    # Initial values
    ph = 6.5
    ec = 1000
    water_temp = 25
    air_temp = 28
    humidity = 65
    moisture = 2000

    stress_state = 0
    stress_counter = 0

    for t in range(n_steps):

        # Natural drift
        ph += np.random.normal(0, 0.02)
        ec += np.random.normal(0, 5)
        water_temp += np.random.normal(0, 0.1)
        air_temp += np.random.normal(0, 0.15)
        humidity += np.random.normal(0, 0.5)
        moisture += np.random.normal(0, 10)

        # Occasionally introduce gradual stress
        if random.random() < 0.01:
            stress_state = random.choice([1, 2])
            stress_counter = random.randint(20, 60)

        if stress_counter > 0:
            if stress_state == 1:
                ec -= 10
                ph -= 0.05
            elif stress_state == 2:
                air_temp += 0.4
                humidity -= 1

            stress_counter -= 1

        # Clamp values
        ph = np.clip(ph, 4.5, 8.5)
        ec = np.clip(ec, 300, 2000)
        water_temp = np.clip(water_temp, 15, 35)
        air_temp = np.clip(air_temp, 18, 45)
        humidity = np.clip(humidity, 20, 95)
        moisture = np.clip(moisture, 500, 3500)

        # Label logic based on CURRENT STATE
        label = 0

        if ec < 600 or ph < 5.5:
            label = 1  # Nutrient stress

        if air_temp > 38 or humidity < 35:
            label = 2  # Environmental stress

        if (
            6.0 <= ph <= 6.8 and
            900 <= ec <= 1100 and
            23 <= water_temp <= 27 and
            26 <= air_temp <= 30 and
            humidity > 60
        ):
            label = 3  # Ready

        data.append([ph, ec, water_temp, air_temp,
                     humidity, moisture, label])

    df = pd.DataFrame(data, columns=[
        "pH", "EC_ppm", "Water_Temp",
        "Air_Temp", "Humidity", "Root_Moisture", "Label"
    ])

    df.to_csv(file_name, index=False)
    print("Dataset created:", file_name)
    print(df["Label"].value_counts())

generate_timeseries_dataset()