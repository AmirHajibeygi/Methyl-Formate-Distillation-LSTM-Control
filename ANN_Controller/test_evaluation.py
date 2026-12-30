import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import joblib
import matplotlib.pyplot as plt
TWIN_MODEL_PATH = "lstm_model_others.keras"
SCALER_PATH = "scaler_Others.pkl"
CONTROLLER_PATH = "ann_pi_controller_v2.keras"
DATA_PATH = "Data.xlsx"               

SEQ_LEN = 150
N_FEATURES = 13
N_STEPS_SIM = 2000                   
BURN_IN_STEPS = 30                    

INTEGRAL_CLIP = 8.0
INTEGRAL_DECAY = 0.95                 
ANTI_WINDUP_SAT_THRESHOLD = 0.95
RATE_LIMIT_FRAC = 0.08               

SP_SCHEDULE = [
    (0,    200,  55.0,  75.0),
    (200,  400,  60.0,  80.0),
    (400,  600,  50.0,  70.0),
    (600,  800,  58.0,  85.0),
    (800,  1000, 52.0,  78.0),
    (1000, 1200, 62.0,  82.0),
    (1200, 1400, 48.0,  68.0),
    (1400, 1600, 56.0,  76.0),
    (1600, 1800, 60.0,  84.0),
    (1800, 2000, 55.0,  75.0),
]

RANDOM_SEED = 45
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

INPUT_NAMES = [
    'Top Product Valve Pos %', 'Bottom Product Valve Pos. %', 'Feed Temp. ( C )',
    'Q Con. (MMcal/h)', 'Q Reb. (MMcal/h)', 'Reflux Rate( kg/h)',
    'MEOH in Feed (kmol/hr)', 'MF in Feed (kmol/hr)', 'H2 in Feed (kmol/hr)'
]
OUTPUT_NAMES = ['Top Temp. ( C )', 'Bottom Temp.( C )', 'Top MF fraction (kg/kg)', 'Top Press. (bar)']

print("Loading models and scaler...")
twin_model = keras.models.load_model(TWIN_MODEL_PATH, compile=False)
twin_model.trainable = False
for layer in twin_model.layers:
    layer.trainable = False

scaler = joblib.load(SCALER_PATH)
mean_ = tf.constant(scaler.mean_, dtype=tf.float32)
scale_ = tf.constant(scaler.scale_, dtype=tf.float32)

controller = keras.models.load_model(CONTROLLER_PATH)

IDX_TOPTEMP, IDX_BOTTEMP, IDX_MFFRAC, IDX_TOPPRESS = 9, 10, 11, 12
IDX_QCON, IDX_QREB = 3, 4
IDX_VALVE_TOP, IDX_VALVE_BOT, IDX_FEEDTEMP = 0, 1, 2
IDX_REFLUX, IDX_MEOH, IDX_MF, IDX_H2 = 5, 6, 7, 8

def load_trajectories(path):
    xls = pd.ExcelFile(path)
    trajectories = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(path, sheet_name=sheet, header=1)
        df = df.dropna(axis=1, how='all')
        if any(c not in df.columns for c in INPUT_NAMES + OUTPUT_NAMES):
            continue
        arr = df[INPUT_NAMES + OUTPUT_NAMES].values.astype(np.float32)
        if arr.shape[0] > SEQ_LEN:
            trajectories.append(arr)
    return trajectories

print("Loading data to compute MV bounds (percentiles)...")
trajectories = load_trajectories(DATA_PATH)
_full = np.vstack(trajectories)
_df = pd.DataFrame(_full, columns=INPUT_NAMES + OUTPUT_NAMES)  

QCON_MIN = float(_df['Q Con. (MMcal/h)'].quantile(0.02))
QCON_MAX = float(_df['Q Con. (MMcal/h)'].quantile(0.98))
QREB_MIN = float(_df['Q Reb. (MMcal/h)'].quantile(0.02))
QREB_MAX = float(_df['Q Reb. (MMcal/h)'].quantile(0.98))

MV_CENTER = tf.constant([(QCON_MIN + QCON_MAX) / 2.0, (QREB_MIN + QREB_MAX) / 2.0], dtype=tf.float32)
MV_HALFRANGE = tf.constant([(QCON_MAX - QCON_MIN) / 2.0, (QREB_MAX - QREB_MIN) / 2.0], dtype=tf.float32)
MV_SLEW_LIMIT = tf.constant([
    RATE_LIMIT_FRAC * (QCON_MAX - QCON_MIN),
    RATE_LIMIT_FRAC * (QREB_MAX - QREB_MIN),
], dtype=tf.float32)

print(f"Q Con bounds (p2‑p98): [{QCON_MIN:.3f}, {QCON_MAX:.3f}] MMcal/h")
print(f"Q Reb bounds (p2‑p98): [{QREB_MIN:.3f}, {QREB_MAX:.3f}] MMcal/h")
print(f"Slew limits per step: Q Con {float(MV_SLEW_LIMIT[0]):.4f} MMcal/h, "
      f"Q Reb {float(MV_SLEW_LIMIT[1]):.4f} MMcal/h")

NOMINAL_RAW = scaler.mean_.copy()
fixed_inputs_raw = tf.constant(
    [NOMINAL_RAW[IDX_VALVE_TOP], NOMINAL_RAW[IDX_VALVE_BOT], NOMINAL_RAW[IDX_FEEDTEMP],
     NOMINAL_RAW[IDX_REFLUX], NOMINAL_RAW[IDX_MEOH], NOMINAL_RAW[IDX_MF], NOMINAL_RAW[IDX_H2]],
    dtype=tf.float32,
)

def get_setpoint(step):
    for start, end, sp_top, sp_bot in SP_SCHEDULE:
        if start <= step < end:
            return sp_top, sp_bot
    return SP_SCHEDULE[-1][2], SP_SCHEDULE[-1][3]   
buffer = tf.zeros((SEQ_LEN, N_FEATURES), dtype=tf.float32)

pv_top = tf.constant(scaler.mean_[IDX_TOPTEMP], dtype=tf.float32)
pv_bot = tf.constant(scaler.mean_[IDX_BOTTEMP], dtype=tf.float32)
mf_frac_prev = tf.constant(scaler.mean_[IDX_MFFRAC], dtype=tf.float32)
top_press_prev = tf.constant(scaler.mean_[IDX_TOPPRESS], dtype=tf.float32)

nominal_action = MV_CENTER
print(f"Burn‑in: running {BURN_IN_STEPS} steps with nominal action...")
for _ in range(BURN_IN_STEPS):
    new_inputs_raw = tf.stack([
        fixed_inputs_raw[0], fixed_inputs_raw[1], fixed_inputs_raw[2],
        nominal_action[0], nominal_action[1],
        fixed_inputs_raw[3], fixed_inputs_raw[4], fixed_inputs_raw[5], fixed_inputs_raw[6],
    ])
    new_outputs_raw = tf.stack([pv_top, pv_bot, mf_frac_prev, top_press_prev])
    new_row_raw = tf.concat([new_inputs_raw, new_outputs_raw], axis=0)
    new_row_scaled = (new_row_raw - mean_) / scale_
    buffer = tf.concat([buffer[1:], new_row_scaled[None, :]], axis=0)
    x_in = buffer[None, :, :]
    y_pred_scaled = twin_model(x_in, training=False)[0]
    y_pred_raw = y_pred_scaled * tf.stack(
        [scale_[IDX_TOPTEMP], scale_[IDX_BOTTEMP], scale_[IDX_MFFRAC], scale_[IDX_TOPPRESS]]
    ) + tf.stack(
        [mean_[IDX_TOPTEMP], mean_[IDX_BOTTEMP], mean_[IDX_MFFRAC], mean_[IDX_TOPPRESS]]
    )
    pv_top, pv_bot, mf_frac_prev, top_press_prev = y_pred_raw[0], y_pred_raw[1], y_pred_raw[2], y_pred_raw[3]

ie_top = tf.constant(0.0, dtype=tf.float32)
ie_bot = tf.constant(0.0, dtype=tf.float32)
prev_raw_action = tf.zeros(2, dtype=tf.float32)          
prev_applied_action = MV_CENTER                         

sp_top_hist, sp_bot_hist = [], []
pv_top_hist, pv_bot_hist = [], []
qcon_hist, qreb_hist = [], []
ie_top_hist, ie_bot_hist = [], []
raw_action_hist = []                                    

print("Starting closed‑loop simulation (2000 steps)...")
for step in range(N_STEPS_SIM):
    sp_top, sp_bot = get_setpoint(step)
    sp_top_t = tf.constant(sp_top, dtype=tf.float32)
    sp_bot_t = tf.constant(sp_bot, dtype=tf.float32)

    e_top_n = (sp_top_t - pv_top) / scale_[IDX_TOPTEMP]
    e_bot_n = (sp_bot_t - pv_bot) / scale_[IDX_BOTTEMP]

    top_saturated = tf.cast(tf.abs(prev_raw_action[0]) > ANTI_WINDUP_SAT_THRESHOLD, tf.float32)
    bot_saturated = tf.cast(tf.abs(prev_raw_action[1]) > ANTI_WINDUP_SAT_THRESHOLD, tf.float32)

    ie_top = INTEGRAL_DECAY * ie_top + (1.0 - top_saturated) * e_top_n
    ie_bot = INTEGRAL_DECAY * ie_bot + (1.0 - bot_saturated) * e_bot_n
    ie_top = tf.clip_by_value(ie_top, -INTEGRAL_CLIP, INTEGRAL_CLIP)
    ie_bot = tf.clip_by_value(ie_bot, -INTEGRAL_CLIP, INTEGRAL_CLIP)

    ie_norm_top = ie_top / INTEGRAL_CLIP
    ie_norm_bot = ie_bot / INTEGRAL_CLIP

    ctrl_in = tf.stack([
        (sp_top_t - mean_[IDX_TOPTEMP]) / scale_[IDX_TOPTEMP],
        (sp_bot_t - mean_[IDX_BOTTEMP]) / scale_[IDX_BOTTEMP],
        (pv_top - mean_[IDX_TOPTEMP]) / scale_[IDX_TOPTEMP],
        (pv_bot - mean_[IDX_BOTTEMP]) / scale_[IDX_BOTTEMP],
        e_top_n, e_bot_n,
        ie_norm_top, ie_norm_bot,
        prev_raw_action[0], prev_raw_action[1],
    ])[None, :]   

    raw_action = controller(ctrl_in, training=False)[0]   
    target_action = MV_CENTER + raw_action * MV_HALFRANGE

    delta = target_action - prev_applied_action
    delta_clipped = tf.clip_by_value(delta, -MV_SLEW_LIMIT, MV_SLEW_LIMIT)
    action = prev_applied_action + delta_clipped
    qcon, qreb = action[0], action[1]

    new_inputs_raw = tf.stack([
        fixed_inputs_raw[0], fixed_inputs_raw[1], fixed_inputs_raw[2],
        qcon, qreb,
        fixed_inputs_raw[3], fixed_inputs_raw[4], fixed_inputs_raw[5], fixed_inputs_raw[6],
    ])
    new_outputs_raw = tf.stack([pv_top, pv_bot, mf_frac_prev, top_press_prev])
    new_row_raw = tf.concat([new_inputs_raw, new_outputs_raw], axis=0)
    new_row_scaled = (new_row_raw - mean_) / scale_
    buffer = tf.concat([buffer[1:], new_row_scaled[None, :]], axis=0)
    x_in = buffer[None, :, :]

    y_pred_scaled = twin_model(x_in, training=False)[0]
    y_pred_raw = y_pred_scaled * tf.stack(
        [scale_[IDX_TOPTEMP], scale_[IDX_BOTTEMP], scale_[IDX_MFFRAC], scale_[IDX_TOPPRESS]]
    ) + tf.stack(
        [mean_[IDX_TOPTEMP], mean_[IDX_BOTTEMP], mean_[IDX_MFFRAC], mean_[IDX_TOPPRESS]]
    )
    pv_top, pv_bot, mf_frac_prev, top_press_prev = y_pred_raw[0], y_pred_raw[1], y_pred_raw[2], y_pred_raw[3]

    sp_top_hist.append(float(sp_top))
    sp_bot_hist.append(float(sp_bot))
    pv_top_hist.append(float(pv_top))
    pv_bot_hist.append(float(pv_bot))
    qcon_hist.append(float(qcon))
    qreb_hist.append(float(qreb))
    ie_top_hist.append(float(ie_top))
    ie_bot_hist.append(float(ie_bot))
    raw_action_hist.append(raw_action.numpy())

    prev_raw_action = raw_action
    prev_applied_action = action

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

axes[0].plot(sp_top_hist, 'r--', label='Top SP', alpha=0.7)
axes[0].plot(pv_top_hist, 'b-', label='Top PV')
axes[0].plot(sp_bot_hist, 'g--', label='Bottom SP', alpha=0.7)
axes[0].plot(pv_bot_hist, 'c-', label='Bottom PV')
axes[0].set_ylabel('Temperature (°C)')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_title('Closed‑Loop Response (2000 steps)')

axes[1].plot(qcon_hist, label='Q Condenser')
axes[1].plot(qreb_hist, label='Q Reboiler')
axes[1].set_ylabel('Duty (MMcal/h)')
axes[1].legend()
axes[1].grid(alpha=0.3)
axes[1].set_title('Manipulated Variables (with slew‑rate limit)')

axes[2].plot(ie_top_hist, label='Integral Top')
axes[2].plot(ie_bot_hist, label='Integral Bottom')
axes[2].set_ylabel('Integral error (std.)')
axes[2].set_xlabel('Simulation step')
axes[2].legend()
axes[2].grid(alpha=0.3)
axes[2].set_title('Integral Accumulators (with anti‑windup and leak)')

plt.tight_layout()
plt.savefig('evaluation_results_long_200_300.png', dpi=150)
plt.close()
print("Long‑horizon evaluation plot saved as 'evaluation_results_long.png'.")

top_error = np.array(sp_top_hist) - np.array(pv_top_hist)
bot_error = np.array(sp_bot_hist) - np.array(pv_bot_hist)

ise_top = np.sum(top_error**2)
iae_top = np.sum(np.abs(top_error))
ise_bot = np.sum(bot_error**2)
iae_bot = np.sum(np.abs(bot_error))

print("\n=== Performance Metrics (over entire 2000‑step simulation) ===")
print(f"Top temperature:  ISE = {ise_top:.2f},  IAE = {iae_top:.2f}")
print(f"Bottom temperature: ISE = {ise_bot:.2f},  IAE = {iae_bot:.2f}")

qcon_mean = np.mean(qcon_hist)
qreb_mean = np.mean(qreb_hist)
print(f"Average Qcon = {qcon_mean:.2f} MMcal/h, Qreb = {qreb_mean:.2f} MMcal/h")

final_offset_top = np.mean(sp_top_hist[-100:]) - np.mean(pv_top_hist[-100:])
final_offset_bot = np.mean(sp_bot_hist[-100:]) - np.mean(pv_bot_hist[-100:])
print(f"Final steady‑state offset (last 100 steps): Top = {final_offset_top:+.3f} °C, Bottom = {final_offset_bot:+.3f} °C")

print("\nEvaluation complete.")