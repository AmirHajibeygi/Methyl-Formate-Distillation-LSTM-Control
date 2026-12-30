import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import matplotlib.pyplot as plt

TWIN_MODEL_PATH = "lstm_model_others.keras"
SCALER_PATH = "scaler_Others.pkl"
DATA_PATH = "Data.xlsx"

SEQ_LEN = 150
N_FEATURES = 13

IDX_VALVE_TOP, IDX_VALVE_BOT, IDX_FEEDTEMP = 0, 1, 2
IDX_QCON, IDX_QREB = 3, 4
IDX_REFLUX, IDX_MEOH, IDX_MF, IDX_H2 = 5, 6, 7, 8
IDX_TOPTEMP, IDX_BOTTEMP, IDX_MFFRAC, IDX_TOPPRESS = 9, 10, 11, 12

INPUT_NAMES = [
    'Top Product Valve Pos %', 'Bottom Product Valve Pos. %', 'Feed Temp. ( C )',
    'Q Con. (MMcal/h)', 'Q Reb. (MMcal/h)', 'Reflux Rate( kg/h)',
    'MEOH in Feed (kmol/hr)', 'MF in Feed (kmol/hr)', 'H2 in Feed (kmol/hr)'
]
OUTPUT_NAMES = ['Top Temp. ( C )', 'Bottom Temp.( C )', 'Top MF fraction (kg/kg)', 'Top Press. (bar)']

N_STEPS_PER_EPISODE = 200
N_EPOCHS = 1000
LEARNING_RATE = 1e-4

LAMBDA_INTEGRAL = 0.05       
LAMBDA_RATE = 0.05          
LAMBDA_U = 0.001

INTEGRAL_DECAY = 1.0         
INTEGRAL_CLIP = 10.0
ANTI_WINDUP_SAT_THRESHOLD = 0.95

RATE_LIMIT_FRAC = 0.03      

GRADIENT_CLIP_NORM = 1.0
RANDOM_SEED = 45

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

print("Loading frozen digital twin plant model and scaler...")
twin_model = keras.models.load_model(TWIN_MODEL_PATH, compile=False)
twin_model.trainable = False
for layer in twin_model.layers:
    layer.trainable = False

scaler = joblib.load(SCALER_PATH)
mean_ = tf.constant(scaler.mean_, dtype=tf.float32)
scale_ = tf.constant(scaler.scale_, dtype=tf.float32)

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

print("Loading data trajectories for buffer seeding and percentile bounds...")
trajectories = load_trajectories(DATA_PATH)
_full = np.vstack(trajectories)
_df = pd.DataFrame(_full, columns=INPUT_NAMES + OUTPUT_NAMES)

QCON_MIN, QCON_MAX = float(_df['Q Con. (MMcal/h)'].quantile(0.02)), float(_df['Q Con. (MMcal/h)'].quantile(0.98))
QREB_MIN, QREB_MAX = float(_df['Q Reb. (MMcal/h)'].quantile(0.02)), float(_df['Q Reb. (MMcal/h)'].quantile(0.98))

MV_CENTER = tf.constant([(QCON_MIN + QCON_MAX) / 2.0, (QREB_MIN + QREB_MAX) / 2.0], dtype=tf.float32)
MV_HALFRANGE = tf.constant([(QCON_MAX - QCON_MIN) / 2.0, (QREB_MAX - QREB_MIN) / 2.0], dtype=tf.float32)
MV_SLEW_LIMIT = tf.constant([
    RATE_LIMIT_FRAC * (QCON_MAX - QCON_MIN),
    RATE_LIMIT_FRAC * (QREB_MAX - QREB_MIN),
], dtype=tf.float32)


SP_TOP_RANGE = (float(_df['Top Temp. ( C )'].quantile(0.15)), float(_df['Top Temp. ( C )'].quantile(0.85)))
SP_BOT_RANGE = (float(_df['Bottom Temp.( C )'].quantile(0.15)), float(_df['Bottom Temp.( C )'].quantile(0.85)))

print(f"Q Con. bounds (p2-p98)   : [{QCON_MIN:.3f}, {QCON_MAX:.3f}] MMcal/h")
print(f"Q Reb. bounds (p2-p98)   : [{QREB_MIN:.3f}, {QREB_MAX:.3f}] MMcal/h")
print(f"Top Temp SP range (p15-p85)   : [{SP_TOP_RANGE[0]:.2f}, {SP_TOP_RANGE[1]:.2f}] C")
print(f"Bottom Temp SP range (p15-p85): [{SP_BOT_RANGE[0]:.2f}, {SP_BOT_RANGE[1]:.2f}] C")

def build_controller():
    inputs = layers.Input(shape=(10,), name="controller_input")
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dense(32, activation="relu")(x)
    raw_action = layers.Dense(2, activation="tanh", name="raw_action")(x)
    return keras.Model(inputs, raw_action, name="ann_pi_controller")

controller = build_controller()
optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

def run_episode(sp_top, sp_bot, init_window_raw, training=True, n_steps=N_STEPS_PER_EPISODE):
    sp_top = tf.convert_to_tensor(sp_top, dtype=tf.float32)
    sp_bot = tf.convert_to_tensor(sp_bot, dtype=tf.float32)

    init_window_tf = tf.convert_to_tensor(init_window_raw, dtype=tf.float32)
    buffer = (init_window_tf - mean_) / scale_  # (SEQ_LEN, 13)

    last_row = init_window_tf[-1]
    fixed_inputs_raw = tf.stack([
        last_row[IDX_VALVE_TOP], last_row[IDX_VALVE_BOT], last_row[IDX_FEEDTEMP],
        last_row[IDX_REFLUX], last_row[IDX_MEOH], last_row[IDX_MF], last_row[IDX_H2],
    ])

    pv_top = last_row[IDX_TOPTEMP]
    pv_bot = last_row[IDX_BOTTEMP]
    mf_frac_prev = last_row[IDX_MFFRAC]
    top_press_prev = last_row[IDX_TOPPRESS]

    prev_applied_action = tf.stack([last_row[IDX_QCON], last_row[IDX_QREB]])
    ie_top = tf.constant(0.0, dtype=tf.float32)
    ie_bot = tf.constant(0.0, dtype=tf.float32)
    prev_raw_action = tf.zeros(2, dtype=tf.float32)

    step_losses = []
    pv_top_hist, pv_bot_hist, action_hist = [], [], []
    rate_penalties = []
    effort_penalties = []

    for step in range(n_steps):
        # Normalized tracking error
        e_top_n = (sp_top - pv_top) / scale_[IDX_TOPTEMP]
        e_bot_n = (sp_bot - pv_bot) / scale_[IDX_BOTTEMP]

        top_sat = tf.cast((prev_applied_action[0] <= QCON_MIN) | (prev_applied_action[0] >= QCON_MAX) | 
                          (tf.abs(prev_raw_action[0]) > ANTI_WINDUP_SAT_THRESHOLD), tf.float32)
        bot_sat = tf.cast((prev_applied_action[1] <= QREB_MIN) | (prev_applied_action[1] >= QREB_MAX) | 
                          (tf.abs(prev_raw_action[1]) > ANTI_WINDUP_SAT_THRESHOLD), tf.float32)

        ie_top = INTEGRAL_DECAY * ie_top + (1.0 - top_sat) * e_top_n
        ie_bot = INTEGRAL_DECAY * ie_bot + (1.0 - bot_sat) * e_bot_n
        ie_top = tf.clip_by_value(ie_top, -INTEGRAL_CLIP, INTEGRAL_CLIP)
        ie_bot = tf.clip_by_value(ie_bot, -INTEGRAL_CLIP, INTEGRAL_CLIP)

        ctrl_in = tf.stack([
            (sp_top - mean_[IDX_TOPTEMP]) / scale_[IDX_TOPTEMP],
            (sp_bot - mean_[IDX_BOTTEMP]) / scale_[IDX_BOTTEMP],
            (pv_top - mean_[IDX_TOPTEMP]) / scale_[IDX_TOPTEMP],
            (pv_bot - mean_[IDX_BOTTEMP]) / scale_[IDX_BOTTEMP],
            e_top_n, e_bot_n,
            ie_top / INTEGRAL_CLIP, ie_bot / INTEGRAL_CLIP,
            prev_raw_action[0], prev_raw_action[1],
        ])[None, :]

        raw_action = controller(ctrl_in, training=training)[0]
        target_action = MV_CENTER + raw_action * MV_HALFRANGE
        delta = target_action - prev_applied_action
        delta_clipped = tf.clip_by_value(delta, -MV_SLEW_LIMIT, MV_SLEW_LIMIT)
        action = prev_applied_action + delta_clipped
        new_inputs_raw = tf.stack([
            fixed_inputs_raw[0], fixed_inputs_raw[1], fixed_inputs_raw[2],
            action[0], action[1],
            fixed_inputs_raw[3], fixed_inputs_raw[4], fixed_inputs_raw[5], fixed_inputs_raw[6],
        ])
        new_outputs_raw = tf.stack([pv_top, pv_bot, mf_frac_prev, top_press_prev])
        new_row_raw = tf.concat([new_inputs_raw, new_outputs_raw], axis=0)
        new_row_scaled = (new_row_raw - mean_) / scale_

        buffer = tf.roll(buffer, shift=-1, axis=0)
        buffer = tf.tensor_scatter_nd_update(buffer, [[SEQ_LEN - 1]], new_row_scaled[None, :])
        y_pred_scaled = twin_model(buffer[None, :, :], training=False)[0]
        y_pred_raw = y_pred_scaled * tf.stack(
            [scale_[IDX_TOPTEMP], scale_[IDX_BOTTEMP], scale_[IDX_MFFRAC], scale_[IDX_TOPPRESS]]
        ) + tf.stack(
            [mean_[IDX_TOPTEMP], mean_[IDX_BOTTEMP], mean_[IDX_MFFRAC], mean_[IDX_TOPPRESS]]
        )
        pv_top, pv_bot, mf_frac_prev, top_press_prev = y_pred_raw[0], y_pred_raw[1], y_pred_raw[2], y_pred_raw[3]

        e_top_new = (sp_top - pv_top) / scale_[IDX_TOPTEMP]
        e_bot_new = (sp_bot - pv_bot) / scale_[IDX_BOTTEMP]
        step_losses.append(e_top_new ** 2 + e_bot_new ** 2)

        if step > 0:
            rate_penalties.append(tf.reduce_sum((raw_action - prev_raw_action) ** 2))
        else:
            rate_penalties.append(0.0)
        effort_penalties.append(tf.reduce_sum(raw_action ** 2))

        pv_top_hist.append(pv_top)
        pv_bot_hist.append(pv_bot)
        action_hist.append(action)

        prev_raw_action = raw_action
        prev_applied_action = action

    tracking_loss = tf.reduce_mean(tf.stack(step_losses))
    integral_penalty = ie_top ** 2 + ie_bot ** 2
    rate_loss = tf.reduce_mean(tf.stack(rate_penalties)) if rate_penalties else 0.0
    effort_loss = tf.reduce_mean(tf.stack(effort_penalties)) if effort_penalties else 0.0

    loss = (tracking_loss
            + LAMBDA_INTEGRAL * integral_penalty
            + LAMBDA_RATE * rate_loss
            + LAMBDA_U * effort_loss)

    return loss, tf.stack(pv_top_hist), tf.stack(pv_bot_hist), tf.stack(action_hist)

def sample_init_window(rng):
    traj = trajectories[rng.integers(0, len(trajectories))]
    start = rng.integers(0, traj.shape[0] - SEQ_LEN)
    return traj[start:start + SEQ_LEN]

train_step_signature = [
    tf.TensorSpec(shape=(), dtype=tf.float32),
    tf.TensorSpec(shape=(), dtype=tf.float32),
    tf.TensorSpec(shape=(SEQ_LEN, N_FEATURES), dtype=tf.float32),
]

@tf.function(input_signature=train_step_signature)
def train_step(sp_top, sp_bot, init_window):
    with tf.GradientTape() as tape:
        loss, _, _, _ = run_episode(sp_top, sp_bot, init_window, training=True)
    grads = tape.gradient(loss, controller.trainable_variables)
    grads, _ = tf.clip_by_global_norm(grads, GRADIENT_CLIP_NORM)
    optimizer.apply_gradients(zip(grads, controller.trainable_variables))
    return loss
print("\nTraining ANN PI Controller (v3)...")
loss_history = []
rng = np.random.default_rng(RANDOM_SEED)

for epoch in range(1, N_EPOCHS + 1):
    sp_top = np.random.uniform(*SP_TOP_RANGE)
    sp_bot = np.random.uniform(*SP_BOT_RANGE)
    init_window = sample_init_window(rng)

    loss_val = float(train_step(
        tf.constant(sp_top, dtype=tf.float32),
        tf.constant(sp_bot, dtype=tf.float32),
        tf.constant(init_window, dtype=tf.float32),
    ).numpy())
    loss_history.append(loss_val)

    if epoch % 50 == 0:
        print(f"Epoch {epoch:04d} | SP_top={sp_top:5.2f}C  SP_bot={sp_bot:5.2f}C | Loss={loss_val:.6f}")
controller.save("ann_pi_controller_v3.keras")
print("\nController saved to ann_pi_controller_v3.keras")

eval_rng = np.random.default_rng(RANDOM_SEED + 1)
TEST_SP_TOP = float(eval_rng.uniform(*SP_TOP_RANGE))
TEST_SP_BOT = float(eval_rng.uniform(*SP_BOT_RANGE))
TEST_STEPS = 300
test_window = sample_init_window(eval_rng)

_, pv_top_hist, pv_bot_hist, action_hist = run_episode(
    tf.constant(TEST_SP_TOP, dtype=tf.float32),
    tf.constant(TEST_SP_BOT, dtype=tf.float32),
    tf.constant(test_window, dtype=tf.float32),
    training=False,
    n_steps=TEST_STEPS,
)

pv_top_hist = pv_top_hist.numpy()
pv_bot_hist = pv_bot_hist.numpy()

print(f"\nEvaluation Setpoints : Top={TEST_SP_TOP:.2f}C | Bottom={TEST_SP_BOT:.2f}C")
print(f"Final PV Response    : Top={pv_top_hist[-1]:.2f}C | Bottom={pv_bot_hist[-1]:.2f}C")
print(f"Steady-State Offset  : Top={TEST_SP_TOP - pv_top_hist[-1]:+.4f}C | Bottom={TEST_SP_BOT - pv_bot_hist[-1]:+.4f}C")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(pv_top_hist, label="Top Temp (PV)", color='blue')
axes[0].axhline(TEST_SP_TOP, color="red", linestyle="--", label="Setpoint")
axes[0].set_title("Top Temperature Control")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Temperature (C)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(pv_bot_hist, label="Bottom Temp (PV)", color='teal')
axes[1].axhline(TEST_SP_BOT, color="red", linestyle="--", label="Setpoint")
axes[1].set_title("Bottom Temperature Control")
axes[1].set_xlabel("Step")
axes[1].set_ylabel("Temperature (C)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("controller_v3_evaluation.png", dpi=150)
plt.close()
print("Evaluation response saved to controller_v3_evaluation.png")
