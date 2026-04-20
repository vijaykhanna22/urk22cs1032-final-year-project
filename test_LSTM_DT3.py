import tkinter as tk
from tkinter import ttk
import serial
import time
import joblib
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ================================================================
#  CONFIG
# ================================================================
SERIAL_PORT  = "COM8"
BAUDRATE     = 9600
TIME_STEPS   = 30
GRAPH_POINTS = 50

BG      = "#0A1510"
PANEL   = "#132218"
CARD    = "#1B3328"
ACCENT  = "#5DFFB2"
ACCENT2 = "#FFD166"
TEXT    = "#E8FFF3"
RED     = "#FF6B6B"
BLUE    = "#6BC5FF"

label_map = {
    0: "🌿 Healthy Growth",
    1: "⚠️ Nutrient Stress",
    2: "🌡️ Environmental Stress",
    3: "✅ Ready for Harvest"
}
label_colors = {0: "#5DFFB2", 1: "#FFD166", 2: "#FF6B6B", 3: "#6BC5FF"}

# ================================================================
#  LOAD MODELS
# ================================================================
try:
    lstm_model  = load_model("tulsi_lstm_timeseries_model.h5")
    lstm_scaler = joblib.load("lstm_scaler.pkl")
    print("✅ LSTM loaded")
except Exception as e:
    lstm_model = None
    print(f"⚠️ LSTM load failed: {e}")

try:
    rf_model  = joblib.load("rf_model.pkl")
    rf_scaler = joblib.load("rf_scaler.pkl")
    print("✅ Random Forest loaded")
except Exception as e:
    rf_model = None
    print(f"⚠️ RF load failed: {e}")

# ================================================================
#  SERIAL
# ================================================================
try:
    esp32 = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=0)
    time.sleep(2)
    print("✅ ESP32 connected")
except:
    esp32 = None
    print("⚠️ Serial not connected – running in demo mode")

# ================================================================
#  SHARED STATE
# ================================================================
sequence_buffer = deque(maxlen=TIME_STEPS)
sensor_buffers  = {s: deque(maxlen=GRAPH_POINTS)
                   for s in ["pH","EC","Water Temp","Air Temp","Humidity","Moisture"]}
health_score    = 100.0
stress_counter  = 0
plant_height    = 3.0
actuator_state      = {"Pump": False, "Fan": False, "Light": False}
last_actuator_state = {"Pump": False, "Fan": False, "Light": False}
manual_override     = {"Pump": False, "Fan": False, "Light": False}

# Latest predictions (shared across tabs)
latest = {
    "ph":0.0,"ec":0.0,"wtemp":0.0,"atemp":0.0,"hum":0.0,"soil":0.0,
    "lstm_class": 0, "lstm_conf": 0.0,
    "rf_class":   0, "rf_conf":  0.0,
    "health": 100.0
}

# ================================================================
#  SERIAL COMMAND
# ================================================================
def send_serial_command(name, state):
    if esp32 is not None and esp32.is_open:
        cmd = {"Pump":('1','2'),"Fan":('3','4'),"Light":('5','6')}
        c = cmd[name][0 if state else 1]
        try:
            esp32.write(c.encode())
            esp32.flush()
        except Exception as e:
            print(f"Serial error: {e}")

# ================================================================
#  ROOT WINDOW
# ================================================================
root = tk.Tk()
root.title("🌱 HydroTwin – LSTM + Random Forest Digital Twin")
root.geometry("1400x900")
root.configure(bg=BG)
root.minsize(1100, 700)

style = ttk.Style()
style.theme_use("default")
style.configure("TNotebook",        background=BG,    borderwidth=0)
style.configure("TNotebook.Tab",    background=CARD,  foreground=TEXT,
                padding=[14,6], font=("Consolas",11,"bold"))
style.map("TNotebook.Tab",
          background=[("selected","#2A5C42")],
          foreground=[("selected", ACCENT)])
style.configure("TFrame", background=BG)

notebook = ttk.Notebook(root)
notebook.pack(expand=True, fill="both", padx=4, pady=4)

# ================================================================
#  HELPERS
# ================================================================
def make_card(parent, **kwargs):
    f = tk.Frame(parent, bg=CARD, relief="flat", bd=0, **kwargs)
    return f

def lbl(parent, text, fg=TEXT, font=("Consolas",10), **kw):
    return tk.Label(parent, text=text, fg=fg, bg=parent["bg"],
                    font=font, **kw)

def section_title(parent, text):
    tk.Label(parent, text=text, fg=ACCENT, bg=parent["bg"],
             font=("Consolas",12,"bold")).pack(anchor="w", padx=8, pady=(8,2))

# ================================================================
#  TAB 1 – DASHBOARD
# ================================================================
dash = tk.Frame(notebook, bg=BG)
notebook.add(dash, text="  📊 Dashboard  ")

# -- top sensor strip --
sensor_strip = tk.Frame(dash, bg=BG)
sensor_strip.pack(fill="x", padx=10, pady=6)
sensor_labels = {}
fields = ["pH","EC","Water Temp","Air Temp","Humidity","Moisture"]
sensor_strip.columnconfigure(list(range(6)), weight=1)
for i, f in enumerate(fields):
    box = make_card(sensor_strip, width=160, height=78)
    box.grid(row=0, column=i, padx=4, sticky="ew")
    box.pack_propagate(False)
    lbl(box, f, fg=ACCENT, font=("Consolas",9,"bold")).pack(pady=(6,0))
    v = tk.Label(box, text="--", fg=TEXT, bg=CARD, font=("Consolas",18,"bold"))
    v.pack()
    sensor_labels[f] = v

# -- model comparison row --
model_row = tk.Frame(dash, bg=BG)
model_row.pack(fill="x", padx=10, pady=4)
model_row.columnconfigure((0,1), weight=1)

# LSTM card
lstm_card = make_card(model_row, height=110)
lstm_card.grid(row=0, column=0, padx=4, sticky="ew")
lstm_card.pack_propagate(False)
lbl(lstm_card, "LSTM  (time-series)", fg=ACCENT, font=("Consolas",10,"bold")).pack(anchor="w", padx=10, pady=(6,0))
lstm_status = tk.Label(lstm_card, text="Waiting…", fg=TEXT, bg=CARD, font=("Consolas",14,"bold"))
lstm_status.pack()
lstm_conf = tk.Label(lstm_card, text="Confidence: --", fg="#888", bg=CARD, font=("Consolas",10))
lstm_conf.pack()

# RF card
rf_card = make_card(model_row, height=110)
rf_card.grid(row=0, column=1, padx=4, sticky="ew")
rf_card.pack_propagate(False)
lbl(rf_card, "Random Forest  (snapshot)", fg=ACCENT2, font=("Consolas",10,"bold")).pack(anchor="w", padx=10, pady=(6,0))
rf_status = tk.Label(rf_card, text="Waiting…", fg=TEXT, bg=CARD, font=("Consolas",14,"bold"))
rf_status.pack()
rf_conf = tk.Label(rf_card, text="Confidence: --", fg="#888", bg=CARD, font=("Consolas",10))
rf_conf.pack()

# -- health bar --
health_row = make_card(dash, height=36)
health_row.pack(fill="x", padx=10, pady=2)
health_row.pack_propagate(False)
health_bar_lbl = tk.Label(health_row, text="Plant Health: 100%", fg=ACCENT,
                           bg=CARD, font=("Consolas",11,"bold"))
health_bar_lbl.pack(side="left", padx=12)
health_canvas = tk.Canvas(health_row, height=20, bg=PANEL, highlightthickness=0)
health_canvas.pack(side="left", fill="x", expand=True, padx=8, pady=8)

def draw_health_bar(score):
    health_canvas.delete("all")
    w = health_canvas.winfo_width() or 400
    fill_w = int(w * score / 100)
    clr = ACCENT if score > 60 else ACCENT2 if score > 30 else RED
    health_canvas.create_rectangle(0, 0, fill_w, 20, fill=clr, outline="")
    health_canvas.create_rectangle(fill_w, 0, w, 20, fill="#0F2A1E", outline="")

# -- live sensor graphs --
fig, axs = plt.subplots(2, 3, figsize=(13, 4))
fig.patch.set_facecolor(BG)
fig.subplots_adjust(hspace=0.5, wspace=0.3)
for ax in axs.flatten():
    ax.set_facecolor(CARD)
    ax.tick_params(colors='white', labelcolor='white', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2A5C42")
graph_canvas = FigureCanvasTkAgg(fig, master=dash)
graph_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=4)

# ================================================================
#  TAB 2 – DIGITAL TWIN 3D
# ================================================================
twin_tab = tk.Frame(notebook, bg=BG)
notebook.add(twin_tab, text="  🌿 Digital Twin  ")

# Top toolbar
twin_toolbar = tk.Frame(twin_tab, bg=PANEL, height=42)
twin_toolbar.pack(fill="x")
twin_toolbar.pack_propagate(False)
tk.Label(twin_toolbar, text="3D Plant Digital Twin", fg=ACCENT,
         bg=PANEL, font=("Consolas",13,"bold")).pack(side="left", padx=12, pady=8)

popout_win = [None]  # mutable ref for pop-out window

def open_popout():
    if popout_win[0] is not None:
        try:
            popout_win[0].lift()
            return
        except:
            pass
    w = tk.Toplevel(root)
    w.title("🌿 Digital Twin – Pop-out")
    w.geometry("700x600")
    w.configure(bg=BG)
    popout_win[0] = w
    _build_3d_widget(w, embedded=False)
    w.protocol("WM_DELETE_WINDOW", lambda: _close_popout(w))

def _close_popout(w):
    popout_win[0] = None
    w.destroy()

tk.Button(twin_toolbar, text="⤢ Pop-out Window", bg="#2A5C42", fg=ACCENT,
          font=("Consolas",10,"bold"), relief="flat", padx=10,
          command=open_popout).pack(side="right", padx=10, pady=6)

# Embedded 3D panel
twin_info_row = tk.Frame(twin_tab, bg=BG)
twin_info_row.pack(fill="x", padx=10, pady=6)

twin_stat_card = make_card(twin_info_row, height=80)
twin_stat_card.pack(fill="x")
twin_stat_card.pack_propagate(False)
twin_lstm_lbl  = tk.Label(twin_stat_card, text="LSTM: --", fg=ACCENT, bg=CARD,
                           font=("Consolas",13,"bold"))
twin_lstm_lbl.pack(side="left", padx=20, pady=10)
twin_rf_lbl    = tk.Label(twin_stat_card, text="RF: --", fg=ACCENT2, bg=CARD,
                           font=("Consolas",13,"bold"))
twin_rf_lbl.pack(side="left", padx=20, pady=10)
twin_health_lbl= tk.Label(twin_stat_card, text="Health: 100%", fg="#7DCEA0", bg=CARD,
                           font=("Consolas",13,"bold"))
twin_health_lbl.pack(side="left", padx=20, pady=10)

# Build 3D plot inside twin_tab
fig3d_main, ax3d_main, canvas3d_main = [None], [None], [None]

def _build_3d_widget(parent, embedded=True):
    f3 = plt.figure(figsize=(7,5) if embedded else (9,7), facecolor=BG)
    a3 = f3.add_subplot(111, projection='3d')
    a3.set_facecolor(CARD)
    a3.set_xlim(0,10); a3.set_ylim(0,10); a3.set_zlim(0,15)
    a3.set_xticks([]); a3.set_yticks([]); a3.set_zticks([])
    a3.set_title("Live Plant Model", color=ACCENT, fontsize=11, pad=6)
    c3 = FigureCanvasTkAgg(f3, master=parent)
    c3.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=6)
    if embedded:
        fig3d_main[0], ax3d_main[0], canvas3d_main[0] = f3, a3, c3
    return f3, a3, c3

_build_3d_widget(twin_tab, embedded=True)

def draw_3d_plant(ax, canvas, height, pred_class):
    ax.cla()
    ax.set_xlim(0,10); ax.set_ylim(0,10); ax.set_zlim(0,15)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_facecolor(CARD)

    stem_color = {0:"#2ECC71", 1:"#F39C12", 2:"#E74C3C", 3:"#1ABC9C"}.get(pred_class,"green")
    leaf_color = {0:"lime",    1:"#E67E22", 2:"#C0392B", 3:"#27AE60"}.get(pred_class,"lime")

    # Stem
    ax.bar3d(4.2, 4.2, 0, 1.5, 1.5, max(0.5, height), color=stem_color, alpha=0.9)

    # Leaves at different heights
    num_leaves = max(2, int(height / 2))
    for i in range(num_leaves):
        lz = (i + 1) * (height / (num_leaves + 1))
        side = 1 if i % 2 == 0 else -1
        ax.plot([5, 5 + side*2.5], [5, 5 + 1.5],
                [lz, lz + 0.4], color=leaf_color, lw=3.5, alpha=0.85)
        ax.plot([5, 5 - side*2.0], [5, 5 - 1.0],
                [lz, lz + 0.3], color=leaf_color, lw=2.5, alpha=0.7)

    # Crown
    if pred_class == 3:
        ax.scatter([5], [5], [height + 0.5], color="#FFD700", s=200, zorder=5)

    ax.set_title(f"Height: {height:.1f}  |  {list(label_map.values())[pred_class].split(' ',1)[1]}",
                 color=ACCENT, fontsize=9, pad=4)
    canvas.draw()

# ================================================================
#  TAB 3 – RANDOM FOREST DETAILS
# ================================================================
rf_tab = tk.Frame(notebook, bg=BG)
notebook.add(rf_tab, text="  🌲 Random Forest  ")

rf_title_bar = tk.Frame(rf_tab, bg=PANEL, height=42)
rf_title_bar.pack(fill="x")
rf_title_bar.pack_propagate(False)
tk.Label(rf_title_bar, text="Random Forest – Snapshot Classifier",
         fg=ACCENT2, bg=PANEL, font=("Consolas",13,"bold")).pack(side="left", padx=12, pady=8)

rf_detail_row = tk.Frame(rf_tab, bg=BG)
rf_detail_row.pack(fill="x", padx=12, pady=8)
rf_detail_row.columnconfigure((0,1), weight=1)

rf_pred_card = make_card(rf_detail_row, height=130)
rf_pred_card.grid(row=0, column=0, padx=4, sticky="ew")
rf_pred_card.pack_propagate(False)
lbl(rf_pred_card, "Current Prediction", fg=ACCENT2,
    font=("Consolas",10,"bold")).pack(anchor="w", padx=10, pady=(8,0))
rf_big_status = tk.Label(rf_pred_card, text="Waiting…", fg=TEXT, bg=CARD,
                          font=("Consolas",16,"bold"))
rf_big_status.pack(pady=4)
rf_big_conf = tk.Label(rf_pred_card, text="Confidence: --", fg="#999", bg=CARD,
                        font=("Consolas",11))
rf_big_conf.pack()

lstm_compare_card = make_card(rf_detail_row, height=130)
lstm_compare_card.grid(row=0, column=1, padx=4, sticky="ew")
lstm_compare_card.pack_propagate(False)
lbl(lstm_compare_card, "LSTM Comparison", fg=ACCENT,
    font=("Consolas",10,"bold")).pack(anchor="w", padx=10, pady=(8,0))
lstm_compare_status = tk.Label(lstm_compare_card, text="Waiting…", fg=TEXT, bg=CARD,
                                font=("Consolas",16,"bold"))
lstm_compare_status.pack(pady=4)
agree_lbl = tk.Label(lstm_compare_card, text="Agreement: --", fg="#999", bg=CARD,
                     font=("Consolas",11))
agree_lbl.pack()

# RF probability bar chart
fig_rf, ax_rf = plt.subplots(figsize=(10, 3.2))
fig_rf.patch.set_facecolor(BG)
ax_rf.set_facecolor(CARD)
ax_rf.tick_params(colors="white", labelcolor="white")
for spine in ax_rf.spines.values():
    spine.set_edgecolor("#2A5C42")
canvas_rf = FigureCanvasTkAgg(fig_rf, master=rf_tab)
canvas_rf.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=8)

def draw_rf_bars(probs):
    ax_rf.cla()
    ax_rf.set_facecolor(CARD)
    labels_short = ["Healthy", "Nutrient\nStress", "Env.\nStress", "Harvest"]
    colors = [label_colors[i] for i in range(4)]
    bars = ax_rf.bar(labels_short, probs, color=colors, width=0.5, alpha=0.85)
    ax_rf.set_ylim(0, 1.05)
    ax_rf.set_ylabel("Probability", color="white", fontsize=9)
    ax_rf.set_title("Random Forest Class Probabilities", color=ACCENT2, fontsize=11)
    ax_rf.tick_params(colors="white", labelcolor="white")
    for bar, p in zip(bars, probs):
        ax_rf.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f"{p:.2f}", ha="center", va="bottom", color="white", fontsize=9)
    for spine in ax_rf.spines.values():
        spine.set_edgecolor("#2A5C42")
    canvas_rf.draw()

# ================================================================
#  TAB 4 – MANUAL CONTROLS
# ================================================================
controls_frame = tk.Frame(notebook, bg=BG)
notebook.add(controls_frame, text="  🔧 Controls  ")

tk.Label(controls_frame, text="Manual Actuator Overrides",
         font=("Consolas",20,"bold"), fg=ACCENT, bg=BG).pack(pady=18)

actuator_panel = make_card(controls_frame)
actuator_panel.pack(padx=60, pady=10, fill="x")

override_btns = {}
manual_btns   = {}

def toggle_override(name):
    manual_override[name] = not manual_override[name]
    on = manual_override[name]
    override_btns[name].config(
        text=f"Override: {'ON ✔' if on else 'OFF'}",
        bg="#2471A3" if on else "#2C3E50")
    manual_btns[name].config(state=tk.NORMAL if on else tk.DISABLED)

def manual_toggle(name):
    if manual_override[name]:
        actuator_state[name] = not actuator_state[name]
        on = actuator_state[name]
        manual_btns[name].config(bg=ACCENT if on else RED, fg="black")
        send_serial_command(name, on)

icons = {"Pump": "💧", "Fan": "🌀", "Light": "💡"}
for name in ["Pump", "Fan", "Light"]:
    row = tk.Frame(actuator_panel, bg=CARD)
    row.pack(fill="x", padx=20, pady=10)
    tk.Label(row, text=f"{icons[name]} {name}", font=("Consolas",15,"bold"),
             fg=TEXT, bg=CARD, width=12).pack(side="left", padx=10)

    ob = tk.Button(row, text="Override: OFF", width=16,
                   font=("Consolas",11), bg="#2C3E50", fg=TEXT, relief="flat",
                   command=lambda n=name: toggle_override(n))
    ob.pack(side="left", padx=14)
    override_btns[name] = ob

    mb = tk.Button(row, text=f"Toggle {name}", width=14,
                   font=("Consolas",11), bg=RED, fg="black", relief="flat",
                   command=lambda n=name: manual_toggle(n), state=tk.DISABLED)
    mb.pack(side="left")
    manual_btns[name] = mb

    # live status dot
    dot = tk.Label(row, text="●", font=("Consolas",18), bg=CARD, fg="#333")
    dot.pack(side="right", padx=20)
    manual_btns[f"_dot_{name}"] = dot

# ================================================================
#  DEMO DATA GENERATOR (when no serial)
# ================================================================
_demo_ph    = 6.5
_demo_ec    = 1000.0
_demo_wt    = 25.0
_demo_at    = 28.0
_demo_hum   = 65.0
_demo_soil  = 2000.0
_demo_t     = 0

def demo_sensor_row():
    global _demo_ph,_demo_ec,_demo_wt,_demo_at,_demo_hum,_demo_soil,_demo_t
    import math, random
    _demo_t += 1
    _demo_ph   = 6.5 + 0.3*math.sin(_demo_t/30) + random.gauss(0,0.02)
    _demo_ec   = 1000 + 150*math.sin(_demo_t/25) + random.gauss(0,5)
    _demo_wt   = 25  + 2*math.sin(_demo_t/40) + random.gauss(0,0.1)
    _demo_at   = 28  + 3*math.sin(_demo_t/35) + random.gauss(0,0.15)
    _demo_hum  = 65  + 10*math.cos(_demo_t/20) + random.gauss(0,0.5)
    _demo_soil = 2000 + 300*math.sin(_demo_t/50) + random.gauss(0,10)
    return _demo_ph, _demo_ec, _demo_wt, _demo_at, _demo_hum, _demo_soil

# ================================================================
#  MAIN UPDATE LOOP
# ================================================================
def update():
    global health_score, stress_counter, plant_height, last_actuator_state

    # --- get sensor data ---
    ph=ec=wtemp=atemp=hum=soil = 0.0
    got_data = False

    if esp32 is not None:
        try:
            if esp32.in_waiting > 0:
                raw = esp32.readline().decode('utf-8', errors='ignore').strip()
                parts = raw.split(',')
                if len(parts) == 7:
                    s_a, s_d, ec_, wt_, at_, hm_, ph_ = map(float, parts)
                    ph,ec,wtemp,atemp,hum,soil = ph_,ec_,wt_,at_,hm_,s_a
                    got_data = True
        except Exception as e:
            print("Serial error:", e)
    else:
        ph,ec,wtemp,atemp,hum,soil = demo_sensor_row()
        got_data = True

    if not got_data:
        root.after(100, update)
        return

    # --- update sensor display ---
    vals = dict(zip(fields, [ph, ec, wtemp, atemp, hum, soil]))
    display_vals = {
        "pH": f"{ph:.2f}", "EC": f"{int(ec)}",
        "Water Temp": f"{wtemp:.1f}°", "Air Temp": f"{atemp:.1f}°",
        "Humidity": f"{int(hum)}%", "Moisture": f"{int(soil)}"
    }
    for f in fields:
        sensor_labels[f].config(text=display_vals[f])
        sensor_buffers[f].append(vals[f])

    # --- live graphs ---
    thresholds = {
        "pH":        (lambda v: 6.0<=v<=6.8, ACCENT, RED),
        "EC":        (lambda v: 800<=v<=1200, ACCENT, RED),
        "Water Temp":(lambda v: 22<=v<=28,   BLUE,   RED),
        "Air Temp":  (lambda v: 26<=v<=32,   BLUE,   RED),
        "Humidity":  (lambda v: v>=55,        ACCENT, RED),
        "Moisture":  (lambda v: True,         "#999", "#999"),
    }
    for i, f in enumerate(fields):
        ax = axs.flatten()[i]
        ax.cla()
        data = list(sensor_buffers[f])
        check, col_ok, col_bad = thresholds[f]
        color = col_ok if check(vals[f]) else col_bad
        ax.plot(data, color=color, lw=1.5)
        ax.fill_between(range(len(data)), data, alpha=0.15, color=color)
        ax.set_title(f, color="white", fontsize=8)
        ax.set_facecolor(CARD)
        ax.tick_params(colors="white", labelcolor="white", labelsize=6)
        for spine in ax.spines.values(): spine.set_edgecolor("#2A5C42")
    graph_canvas.draw()

    # --- Random Forest prediction (instant, per-row) ---
    rf_class, rf_prob_all = 0, [0.25]*4
    if rf_model is not None:
        try:
            row = np.array([[ph, ec, wtemp, atemp, hum, soil]])
            row_scaled = rf_scaler.transform(row)
            rf_prob_all = rf_model.predict_proba(row_scaled)[0].tolist()
            rf_class = int(np.argmax(rf_prob_all))
            rf_conf_val = max(rf_prob_all)*100
            latest["rf_class"] = rf_class
            latest["rf_conf"]  = rf_conf_val
            lbl_text = label_map[rf_class]
            col = label_colors[rf_class]
            rf_status.config(text=lbl_text, fg=col)
            rf_conf.config(text=f"Confidence: {rf_conf_val:.1f}%")
            rf_big_status.config(text=lbl_text, fg=col)
            rf_big_conf.config(text=f"Confidence: {rf_conf_val:.1f}%")
            draw_rf_bars(rf_prob_all)
        except Exception as e:
            print("RF error:", e)

    # --- LSTM prediction (needs 30-step buffer) ---
    lstm_class, lstm_conf_val = latest["lstm_class"], latest["lstm_conf"]
    if lstm_model is not None:
        try:
            row = np.array([[ph, ec, wtemp, atemp, hum, soil]])
            row_scaled = lstm_scaler.transform(row)
            sequence_buffer.append(row_scaled[0])
            if len(sequence_buffer) == TIME_STEPS:
                seq = np.expand_dims(np.array(sequence_buffer), axis=0)
                pred = lstm_model.predict(seq, verbose=0)[0]
                lstm_class = int(np.argmax(pred))
                lstm_conf_val = float(np.max(pred))*100
                latest["lstm_class"] = lstm_class
                latest["lstm_conf"]  = lstm_conf_val
                col = label_colors[lstm_class]
                lstm_status.config(text=label_map[lstm_class], fg=col)
                lstm_conf.config(text=f"Confidence: {lstm_conf_val:.1f}%")
                lstm_compare_status.config(text=label_map[lstm_class], fg=col)
        except Exception as e:
            print("LSTM error:", e)

    # --- agreement label ---
    if latest["lstm_conf"] > 0:
        agree = latest["lstm_class"] == latest["rf_class"]
        agree_lbl.config(
            text="✔ Models Agree" if agree else "✘ Models Disagree",
            fg=ACCENT if agree else RED)

    # --- health score ---
    if lstm_class in (1,2):
        stress_counter += 1
        health_score = max(0, health_score - 0.8)
        if not manual_override["Fan"]:   actuator_state["Fan"]   = True
        if not manual_override["Pump"]:  actuator_state["Pump"]  = True
    else:
        stress_counter = 0
        health_score = min(100, health_score + 0.4)
        if not manual_override["Fan"]:   actuator_state["Fan"]   = False
        if not manual_override["Pump"]:  actuator_state["Pump"]  = False
        if not manual_override["Light"]: actuator_state["Light"] = (lstm_class == 3)

    latest["health"] = health_score
    health_bar_lbl.config(text=f"Plant Health: {int(health_score)}%")
    draw_health_bar(health_score)

    # actuator status dots + serial
    for k in ["Pump","Fan","Light"]:
        on = actuator_state[k]
        dot_key = f"_dot_{k}"
        if dot_key in manual_btns:
            manual_btns[dot_key].config(fg=ACCENT if on else "#333")
        manual_btns[k].config(bg=ACCENT if on else RED)
        if on != last_actuator_state[k]:
            send_serial_command(k, on)
            last_actuator_state[k] = on

    # --- 3D plant (embedded) ---
    plant_height = min(14, plant_height + (0.25 if lstm_class==0 else -0.1 if lstm_class in (1,2) else 0.05))
    plant_height = max(1.0, plant_height)
    if ax3d_main[0] and canvas3d_main[0]:
        draw_3d_plant(ax3d_main[0], canvas3d_main[0], plant_height, lstm_class)

    # update twin tab labels
    twin_lstm_lbl.config(text=f"LSTM: {label_map[lstm_class]}", fg=label_colors[lstm_class])
    twin_rf_lbl.config(text=f"RF: {label_map[rf_class]}", fg=label_colors[rf_class])
    twin_health_lbl.config(text=f"Health: {int(health_score)}%")

    root.after(600, update)

update()
root.mainloop()
