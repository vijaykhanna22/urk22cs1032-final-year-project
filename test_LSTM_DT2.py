import tkinter as tk
import serial
import time
import joblib
import numpy as np
import pandas as pd
from collections import deque
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyArrowPatch
from matplotlib import animation

# ---------------- CONFIG ----------------
SERIAL_PORT = "COM10"
BAUDRATE = 9600
TIME_STEPS = 30
GRAPH_POINTS = 50  # points to show in live graph


# ---------------- LOAD LSTM MODEL ----------------
model = load_model("tulsi_lstm_timeseries_model.h5")
scaler = joblib.load("lstm_scaler.pkl")
print("✅ LSTM loaded")

# ---------------- LABELS ----------------
label_map = {0: "Healthy Growth", 1: "Nutrient Stress", 2: "Environmental Stress", 3: "Ready for Harvest"}

# ---------------- SERIAL INIT ----------------
try:
    esp32 = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
    time.sleep(2)
    print("✅ ESP32 connected")
except:
    esp32 = None
    print("⚠️ Serial not connected")

# ---------------- DIGITAL TWIN STATE ----------------
sequence_buffer = deque(maxlen=TIME_STEPS)
sensor_buffers = {s: deque(maxlen=GRAPH_POINTS) for s in ["pH", "EC", "Water Temp", "Air Temp", "Humidity", "Moisture"]}
health_score = 100
stress_counter = 0
actuator_state = {"Pump": False, "Fan": False, "Light": False}
last_actuator_state = {"Pump": False, "Fan": False, "Light": False}

def send_serial_command(name, state):
    if esp32 is not None and esp32.is_open:
        cmd_str = ""
        if name == "Pump":
            cmd_str = '1' if state else '2'
        elif name == "Fan":
            cmd_str = '3' if state else '4'
        elif name == "Light":
            cmd_str = '5' if state else '6'
            
        if cmd_str:
            try:
                esp32.write(cmd_str.encode('utf-8'))
                esp32.flush()
                print(f"--> OUT: {name} {'ON' if state else 'OFF'} (Cmd: {cmd_str})")
            except Exception as e:
                print(f"Failed to send command {cmd_str} to ESP32: {e}")

# ---------------- GUI ----------------
from tkinter import ttk

root = tk.Tk()
root.title("🌱 LSTM Hydroponic Digital Twin – Live Graph + 3D Leaves")
root.geometry("1300x1000")
root.configure(bg="#0E1A16")
ACCENT = "#5DFFB2"
TEXT = "#EFFFF5"

# Notebook for Pages
style = ttk.Style()
style.configure("TNotebook", background="#0E1A16", borderwidth=0)
style.configure("TNotebook.Tab", background="#1E3D2F", foreground="white", padding=[10, 5], font=("Segoe UI", 12))
style.map("TNotebook.Tab", background=[("selected", "#347355")], foreground=[("selected", "white")])

notebook = ttk.Notebook(root)
notebook.pack(expand=True, fill="both")

# Dashboard Page
dashboard_frame = tk.Frame(notebook, bg="#0E1A16")
dashboard_frame.pack(expand=True, fill="both")
notebook.add(dashboard_frame, text="Dashboard")

# Controls Page
controls_frame = tk.Frame(notebook, bg="#0E1A16")
notebook.add(controls_frame, text="Manual Controls")

# ---------------- SENSOR DISPLAY ----------------
sensor_frame = tk.Frame(dashboard_frame, bg="#0E1A16")
sensor_frame.pack(pady=5, fill="x")
sensor_labels = {}
fields = ["pH", "EC", "Water Temp", "Air Temp", "Humidity", "Moisture"]

for i, f in enumerate(fields):
    box = tk.Frame(sensor_frame, bg="#1E3D2F", width=120, height=80)
    box.grid(row=0, column=i, padx=5)
    box.pack_propagate(False)
    tk.Label(box, text=f, fg=ACCENT, bg="#1E3D2F").pack()
    val = tk.Label(box, text="--", fg=TEXT, bg="#1E3D2F", font=("Segoe UI", 14, "bold"))
    val.pack()
    sensor_labels[f] = val

# ---------------- DIGITAL TWIN PANEL ----------------
twin_frame = tk.Frame(dashboard_frame, bg="#1E3D2F", width=900, height=150)
twin_frame.pack(pady=10, fill="x")
twin_frame.pack_propagate(False)

status_label = tk.Label(twin_frame, text="Waiting for data...", font=("Segoe UI", 18, "bold"), fg="white", bg="#1E3D2F")
status_label.pack(pady=5)
confidence_label = tk.Label(twin_frame, text="Confidence: --", font=("Segoe UI", 14), fg=ACCENT, bg="#1E3D2F")
confidence_label.pack()
health_label = tk.Label(twin_frame, text="Plant Health Score: 100%", font=("Segoe UI", 14), fg="#7DCEA0", bg="#1E3D2F")
health_label.pack()

# ---------------- LIVE TIME-SERIES GRAPH ----------------
fig, axs = plt.subplots(2,3, figsize=(12,5))
fig.patch.set_facecolor("#0E1A16")
for ax in axs.flatten():
    ax.set_facecolor("#1E3D2F")
    ax.tick_params(colors='white', labelcolor='white')
canvas = FigureCanvasTkAgg(fig, master=dashboard_frame)
canvas.get_tk_widget().pack(pady=10, fill="both", expand=True)

# ---------------- 3D PLANT LEAF ANIMATION ----------------
fig3d = plt.figure(figsize=(5,4), facecolor="#0E1A16")
ax3d = fig3d.add_subplot(111, projection='3d')
ax3d.set_facecolor("#1E3D2F")
ax3d.set_xlim(0,10); ax3d.set_ylim(0,10); ax3d.set_zlim(0,15)
ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])
canvas3d = FigureCanvasTkAgg(fig3d, master=dashboard_frame)
canvas3d.get_tk_widget().pack(side=tk.RIGHT, padx=10, expand=True, fill="both")

plant_height = 0
leaves = []

def draw_leaf(ax, x, y, z, size=2):
    leaf = FancyArrowPatch((x, y), (x+size, y), mutation_scale=20, color='green', lw=3)
    ax.add_patch(leaf)
    art3d.pathpatch_2d_to_3d(leaf, z=z, zdir="z")
    return leaf

# ---------------- ACTUATOR CONTROLS PAGE ----------------
manual_override = {"Pump": False, "Fan": False, "Light": False}

def toggle_override(name):
    manual_override[name] = not manual_override[name]
    override_btns[name].config(text=f"{name} Override: {'ON' if manual_override[name] else 'OFF'}", 
                               bg="#3498DB" if manual_override[name] else "#34495E")
    if manual_override[name]:
        manual_btns[name].config(state=tk.NORMAL)
    else:
        manual_btns[name].config(state=tk.DISABLED)

def manual_toggle(name):
    if manual_override[name]:
        actuator_state[name] = not actuator_state[name]
        manual_btns[name].config(bg="#5DFFB2" if actuator_state[name] else "#F1948A")
        send_serial_command(name, actuator_state[name])

tk.Label(controls_frame, text="Manual Actuator Overrides", font=("Segoe UI", 24, "bold"), fg=ACCENT, bg="#0E1A16").pack(pady=20)

actuator_panel = tk.Frame(controls_frame, bg="#1E3D2F", width=600, height=400)
actuator_panel.pack(pady=20)
actuator_panel.pack_propagate(False)

override_btns = {}
manual_btns = {}

for i, name in enumerate(["Pump", "Fan", "Light"]):
    row_frame = tk.Frame(actuator_panel, bg="#1E3D2F")
    row_frame.pack(pady=15, fill="x", padx=50)
    
    # Title
    tk.Label(row_frame, text=name, font=("Segoe UI", 16, "bold"), fg="white", bg="#1E3D2F", width=10).pack(side="left")
    
    # Override Toggle
    ob = tk.Button(row_frame, text=f"{name} Override: OFF", width=18, font=("Segoe UI", 12), bg="#34495E", fg="white", command=lambda n=name: toggle_override(n))
    ob.pack(side="left", padx=20)
    override_btns[name] = ob
    
    # Custom Toggle Button
    mb = tk.Button(row_frame, text=f"Toggle {name}", width=15, font=("Segoe UI", 12), bg="#F1948A", fg="black", command=lambda n=name: manual_toggle(n), state=tk.DISABLED)
    mb.pack(side="left")
    manual_btns[name] = mb

# ---------------- UPDATE LOOP ----------------
def update():
    global health_score, stress_counter, plant_height, leaves, last_actuator_state

    if esp32 is None:
        status_label.config(text="ESP32 not connected - Waiting.")
        root.after(1000, update)
        return

    try:
        if esp32.in_waiting == 0:
            # Non-blocking return if no data is available
            root.after(100, update)
            return
            
        raw = esp32.readline().decode('utf-8', errors='ignore').strip()
        if not raw:
            root.after(100, update)
            return

        parts = raw.split(',')
        if len(parts) != 7:
            print(f"Skipping bad data from ESP32: {raw}")
            root.after(100, update)
            return
    except Exception as e:
        print("Serial access error:", e)
        root.after(500, update)
        return

    try:
        soil_a, soil_d, ec, wtemp, atemp, hum, ph = map(float, parts)
        sensor_labels["pH"].config(text=f"{ph:.2f}")
        sensor_labels["EC"].config(text=f"{int(ec)}")
        sensor_labels["Water Temp"].config(text=f"{wtemp:.1f}")
        sensor_labels["Air Temp"].config(text=f"{atemp:.1f}")
        sensor_labels["Humidity"].config(text=f"{int(hum)}%")
        sensor_labels["Moisture"].config(text=f"{int(soil_a)}")

        # ---- Live Graph Buffers ----
        for key, val in zip(fields, [ph, ec, wtemp, atemp, hum, soil_a]):
            sensor_buffers[key].append(val)

        # ---- Color-coded graphs ----
        for i, f in enumerate(fields):
            axs.flatten()[i].cla()
            data = list(sensor_buffers[f])
            # color logic based on stress
            if f=="pH":
                color = 'green' if 6.0<=ph<=6.8 else 'red'
            elif f=="EC":
                color = 'green' if 800<=ec<=1200 else 'red'
            elif f=="Water Temp":
                color = 'green' if 22<=wtemp<=28 else 'red'
            elif f=="Air Temp":
                color = 'green' if 26<=atemp<=32 else 'red'
            elif f=="Humidity":
                color = 'green' if hum>=55 else 'red'
            else:
                color='cyan'
            axs.flatten()[i].plot(data, color=color)
            axs.flatten()[i].set_title(f, color='white')
            axs.flatten()[i].set_facecolor("#1E3D2F")
        canvas.draw()

        # ---- LSTM Prediction ----
        row = np.array([[ph, ec, wtemp, atemp, hum, soil_a]])
        row_scaled = scaler.transform(row)
        sequence_buffer.append(row_scaled[0])

        if len(sequence_buffer) == TIME_STEPS:
            seq = np.expand_dims(np.array(sequence_buffer), axis=0)
            prediction = model.predict(seq, verbose=0)[0]
            pred_class = np.argmax(prediction)
            confidence = np.max(prediction) * 100

            status_label.config(text=label_map[pred_class])
            confidence_label.config(text=f"Confidence: {confidence:.2f}%")

            # ---- Health Score & Actuator (Respect Override) ----
            if pred_class in (1,2):
                stress_counter += 1
                health_score -= 1
                if not manual_override["Fan"]: actuator_state["Fan"] = True
                if not manual_override["Pump"]: actuator_state["Pump"] = True
            else:
                stress_counter = 0
                health_score += 0.5
                if not manual_override["Fan"]: actuator_state["Fan"] = False
                if not manual_override["Pump"]: actuator_state["Pump"] = False
                if not manual_override["Light"]: actuator_state["Light"] = pred_class==3

            health_score = max(0, min(100, health_score))
            health_label.config(text=f"Plant Health Score: {int(health_score)}%")
            # Update actuator buttons color and send serial commands if changed
            for k, b in manual_btns.items():
                b.config(bg="#5DFFB2" if actuator_state[k] else "#F1948A")
                if actuator_state[k] != last_actuator_state[k]:
                    send_serial_command(k, actuator_state[k])
                    last_actuator_state[k] = actuator_state[k]

            # ---- 3D Plant Leaf Animation ----
            ax3d.cla()
            ax3d.set_xlim(0,10); ax3d.set_ylim(0,10); ax3d.set_zlim(0,15)
            ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])
            plant_height = min(15, plant_height + 0.2 if pred_class==0 else max(0, plant_height - 0.1))
            # Draw main stem
            ax3d.bar3d(4,4,0, 2,2, plant_height, color='green')
            # Draw leaves
            for i in range(3):
                ax3d.plot([5,5.5],[5,5.5],[plant_height-1,plant_height+i], color='lime', lw=3)
            canvas3d.draw()

    except Exception as e:
        print("Data error:", e)

    root.after(600, update)

update()
root.mainloop()