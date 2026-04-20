import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- CREATE RESULTS FOLDER ----------------
RESULTS_DIR = "rf_results"
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)

# ---------------- LOAD DATA ----------------
df = pd.read_csv("tulsi_timeseries_dataset.csv")

feature_cols = [
    "pH", "EC_ppm", "Water_Temp",
    "Air_Temp", "Humidity", "Root_Moisture"
]

X = df[feature_cols].values
y = df["Label"].values

# ---------------- SCALE DATA ----------------
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Save scaler
scaler_path = os.path.join(RESULTS_DIR, "rf_scaler.pkl")
joblib.dump(scaler, scaler_path)

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42
)

# ---------------- RANDOM FOREST MODEL ----------------
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

# ---------------- EVALUATE MODEL ----------------
accuracy = rf_model.score(X_test, y_test)
print("Random Forest Accuracy:", accuracy)

y_pred = rf_model.predict(X_test)

class_report = classification_report(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("\nClassification Report:")
print(class_report)

# Save results to text file
results_path = os.path.join(RESULTS_DIR, "evaluation_metrics.txt")
with open(results_path, "w") as f:
    f.write(f"Random Forest Accuracy: {accuracy}\n\n")
    f.write("Classification Report:\n")
    f.write(class_report)
    f.write("\n\nConfusion Matrix:\n")
    f.write(str(conf_matrix))

# ---------------- SAVE MODEL ----------------
model_path = os.path.join(RESULTS_DIR, "rf_model.pkl")
joblib.dump(rf_model, model_path)

# ---------------- SAVE AS IMAGES ----------------
# Plot and save confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title('Random Forest Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'))
plt.close()

# Plot and save classification report
report_dict = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df_scores = report_df.drop('support', axis=1) # Drop support column for better color scaling
plt.figure(figsize=(8, 6))
sns.heatmap(report_df_scores, annot=True, cmap='Blues', fmt='.2f', vmin=0, vmax=1)
plt.title('Classification Report Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'classification_report_heatmap.png'))
plt.close()

# Plot and save feature importance
plt.figure(figsize=(10, 6))
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
features = df[feature_cols].columns
sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette='viridis', hue=[features[i] for i in indices])
plt.title('Random Forest Feature Importance')
plt.xlabel('Relative Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'))
plt.close()

print(f"\nRandom Forest results, images, and models saved successfully in the '{RESULTS_DIR}' folder.")