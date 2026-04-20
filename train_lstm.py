import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

# ---------------- LOAD DATA ----------------
df = pd.read_csv("tulsi_timeseries_dataset.csv")

feature_cols = [
    "pH", "EC_ppm", "Water_Temp",
    "Air_Temp", "Humidity", "Root_Moisture"
]

X = df[feature_cols].values
y = df["Label"].values

# ---------------- SCALE ----------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "lstm_scaler.pkl")

# ---------------- CREATE SEQUENCES ----------------
def create_sequences(X, y, time_steps=30):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i+time_steps])
        ys.append(y[i+time_steps])
    return np.array(Xs), np.array(ys)

TIME_STEPS = 30
X_seq, y_seq = create_sequences(X_scaled, y, TIME_STEPS)

y_seq = to_categorical(y_seq, num_classes=4)

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq,
    test_size=0.2,
    random_state=42
)

# ---------------- MODEL ----------------
model = Sequential([
    Bidirectional(LSTM(128, return_sequences=True),
                  input_shape=(TIME_STEPS, X_seq.shape[2])),
    Dropout(0.3),

    LSTM(64),
    Dropout(0.3),

    Dense(64, activation='relu'),
    Dense(4, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.0003),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---------------- TRAIN ----------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=8,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

# --- SAVE TRAINING GRAPH FOR PPT ---
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.legend()

plt.tight_layout()
plt.savefig("accuracy_loss_graph.png")
print("📸 Saved accuracy_loss_graph.png")
plt.close()


# ---------------- EVALUATE ----------------
loss, acc = model.evaluate(X_test, y_test)
print("Test Accuracy:", acc)

# ---------------- REPORT ----------------
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

print(classification_report(y_true_classes, y_pred_classes))

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_true_classes, y_pred_classes)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix")

# --- SAVE CONFUSION MATRIX FOR PPT ---
plt.savefig("confusion_matrix.png")
print("📸 Saved confusion_matrix.png")
plt.close()


# ---------------- SAVE ----------------
model.save("tulsi_lstm_timeseries_model.h5")