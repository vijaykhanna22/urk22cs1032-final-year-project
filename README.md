# HydroponicsLSTM Digital Twin

This project simulates a hydroponics system utilizing Machine Learning (LSTM and Random Forest models) for environmental forecasting and a Digital Twin graphical interface to monitor and control sensors and actuators. It is specifically tailored for a Tulsi hydroponic setup.

## Features

- **Data Generation & Models**: Scripts to generate synthetic time-series sensor datasets (`gen_dataset.py`) and train machine learning models (`train_lstm.py`, `train_random_forest.py`).
- **Trained AI Models**: Includes pre-trained `.h5` LSTM and `.pkl` Random Forest models for predicting the necessary adjustments to environmental parameters.
- **Digital Twin GUI**: The primary monitoring system (`test_LSTM_DT2.py`, `test_LSTM_DT3.py`) displaying sensor readings in real-time, predicting future states using an LSTM Network, and offering manual override bounds for actuators (Water Pump, Grow Lights, Nutrient Pump).

## Included Files

- `train_lstm.py` & `train_random_forest.py`: For training the predictive models.
- `test_LSTM_DT2.py` & `test_LSTM_DT3.py`: Digital Twin interfaces for the system.
- `gen_dataset.py`: Utility script to generate environmental simulation data.
- Dataset CSVs: `tulsi_hydroponic_dataset.csv`, `tulsi_timeseries_dataset.csv`
- Trained Models: `.h5` and `.pkl` model weights along with the scaler configurations (`lstm_scaler.pkl`, `rf_scaler.pkl`).

## Setup

1. Clone this repository.
2. Ensure you have Python installed.
3. Install the dependencies via `pip install -r requirements.txt` (or if you are using an existing virtual environment with Tkinter, Pandas, Numpy, Scikit-learn, joblib, and TensorFlow/Keras).
4. Run the Digital Twin simulation:
   ```bash
   python test_LSTM_DT3.py
   ```
