import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import joblib
from scipy.signal import medfilt

FILE_PATH = 'Data.xlsx'
SEQ_LEN = 250                    
EPOCHS = 50
BATCH_SIZE = 64
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
RANDOM_SEED = 42

PREDICT_DELTA = True

INPUT_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8]
TARGET_COLS = [13, 14]
def load_all_sheets(file_path):
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    print(f"Found sheets: {sheet_names}")

    all_data = []
    for sheet in sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet, header=1)
        df = df.dropna(axis=1, how='all')
        df = df.loc[:, df.columns != 'sample']
        input_cols = df.columns[:9]   
        output_cols = df.columns[9:]  
        data = np.hstack([df[input_cols].values, df[output_cols].values])
        data = data[~np.isnan(data).any(axis=1)]
        data[:, 13] = medfilt(data[:, 13], kernel_size=5)
        data[:, 14] = medfilt(data[:, 14], kernel_size=5)
        all_data.append(data)

    combined = np.vstack(all_data)
    print(f"Total combined samples: {combined.shape[0]}")
    return combined
def create_sequences(data, input_cols, target_cols, seq_len, predict_delta=True):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i, input_cols])
        if predict_delta:
            y.append(data[i, target_cols] - data[i-1, target_cols])
        else:
            y.append(data[i, target_cols])
    return np.array(X), np.array(y)
def batch_generator(X, y, batch_size):
    num_samples = X.shape[0]
    while True:
        indices = np.random.permutation(num_samples)
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            idx = indices[start:end]
            yield X[idx], y[idx]
def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(128, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.3))
    model.add(LSTM(64, return_sequences=False))
    model.add(Dropout(0.3))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(2))   # two levels
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='mse', metrics=['mae'])
    return model
def predict_next_levels(current_inputs, history_buffer,
                        model, scaler, predict_delta=True, seq_len=250):
    scaled_current = scaler.transform(current_inputs.reshape(1, -1))[0]
    updated_buffer = np.vstack([history_buffer[1:], scaled_current])
    X_input = updated_buffer.reshape(1, seq_len, -1)
    y_pred_scaled = model.predict(X_input, verbose=0)[0]   
    dummy = np.zeros((1, scaler.n_features_in_))
    dummy[0, TARGET_COLS] = y_pred_scaled
    y_pred_real = scaler.inverse_transform(dummy)[0, TARGET_COLS]

    if predict_delta:
        pass
    return y_pred_real, updated_buffer
def main():
    print("Loading data...")
    data = load_all_sheets(FILE_PATH)

    n = len(data)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    print(f"Train: {train_data.shape[0]}, Val: {val_data.shape[0]}, Test: {test_data.shape[0]}")

    scaler = StandardScaler()
    scaler.fit(train_data)   
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)
    train_inputs = train_scaled[:, INPUT_COLS]
    train_targets = train_scaled[:, TARGET_COLS]
    val_inputs = val_scaled[:, INPUT_COLS]
    val_targets = val_scaled[:, TARGET_COLS]
    test_inputs = test_scaled[:, INPUT_COLS]
    test_targets = test_scaled[:, TARGET_COLS]

    print(f"Creating sequences (delta={PREDICT_DELTA})...")
    train_stacked = np.hstack([train_inputs, train_targets])
    val_stacked = np.hstack([val_inputs, val_targets])
    test_stacked = np.hstack([test_inputs, test_targets])

    X_train, y_train = create_sequences(
        train_stacked,
        input_cols=list(range(train_inputs.shape[1])),
        target_cols=[train_inputs.shape[1], train_inputs.shape[1]+1],
        seq_len=SEQ_LEN,
        predict_delta=PREDICT_DELTA
    )
    X_val, y_val = create_sequences(
        val_stacked,
        input_cols=list(range(val_inputs.shape[1])),
        target_cols=[val_inputs.shape[1], val_inputs.shape[1]+1],
        seq_len=SEQ_LEN,
        predict_delta=PREDICT_DELTA
    )
    X_test, y_test = create_sequences(
        test_stacked,
        input_cols=list(range(test_inputs.shape[1])),
        target_cols=[test_inputs.shape[1], test_inputs.shape[1]+1],
        seq_len=SEQ_LEN,
        predict_delta=PREDICT_DELTA
    )

    print(f"Train sequences: {X_train.shape}")
    print(f"Val sequences: {X_val.shape}")
    print(f"Test sequences: {X_test.shape}")

    print("Building model...")
    model = build_model((SEQ_LEN, X_train.shape[2]))
    model.summary()

    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

    train_gen = batch_generator(X_train, y_train, BATCH_SIZE)
    val_gen = batch_generator(X_val, y_val, BATCH_SIZE)

    steps_per_epoch = max(1, len(X_train) // BATCH_SIZE)
    validation_steps = max(1, len(X_val) // BATCH_SIZE)

    print("Training...")
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=EPOCHS,
        callbacks=[early_stop, lr_scheduler],
        verbose=1
    )

    print("\nEvaluating on test set...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss (MSE): {test_loss:.6f}")
    print(f"Test MAE:        {test_mae:.6f}")
    y_pred_scaled = model.predict(X_test, verbose=0)   
    print("\nGenerating full timeline plot for levels...")
    y_pred_val_scaled = model.predict(X_val, verbose=0)
    y_pred_test_scaled = model.predict(X_test, verbose=0)
    if PREDICT_DELTA:
        def reconstruct_levels_from_deltas(scaled_deltas, initial_levels_raw, scaler):
            dummy_delta = np.zeros((scaled_deltas.shape[0], scaler.n_features_in_))
            dummy_delta[:, TARGET_COLS] = scaled_deltas
            deltas_orig = scaler.inverse_transform(dummy_delta)[:, TARGET_COLS]

            abs_levels = np.zeros_like(deltas_orig)
            abs_levels[0] = initial_levels_raw + deltas_orig[0]
            for i in range(1, len(deltas_orig)):
                abs_levels[i] = abs_levels[i-1] + deltas_orig[i]
            return abs_levels
        init_val_levels = val_data[SEQ_LEN-1, TARGET_COLS]
        pred_val_abs = reconstruct_levels_from_deltas(y_pred_val_scaled, init_val_levels, scaler)

        init_test_levels = test_data[SEQ_LEN-1, TARGET_COLS]
        pred_test_abs = reconstruct_levels_from_deltas(y_pred_test_scaled, init_test_levels, scaler)

    else:
        dummy_val = np.zeros((y_pred_val_scaled.shape[0], scaler.n_features_in_))
        dummy_val[:, TARGET_COLS] = y_pred_val_scaled
        pred_val_abs = scaler.inverse_transform(dummy_val)[:, TARGET_COLS]

        dummy_test = np.zeros((y_pred_test_scaled.shape[0], scaler.n_features_in_))
        dummy_test[:, TARGET_COLS] = y_pred_test_scaled
        pred_test_abs = scaler.inverse_transform(dummy_test)[:, TARGET_COLS]
    full_actual = data[:, TARGET_COLS]
    full_pred = np.full_like(full_actual, np.nan)

    val_start = train_end + SEQ_LEN
    val_end = val_start + len(pred_val_abs)
    full_pred[val_start:val_end, :] = pred_val_abs

    test_start = val_end   
    test_end = test_start + len(pred_test_abs)
    full_pred[test_start:test_end, :] = pred_test_abs

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    time = np.arange(len(full_actual))
    level_names = ['Drum Level (Con)', 'Sump Level (Reb)']
    split1 = train_end
    split2 = train_end + val_data.shape[0]

    for i, (ax, name) in enumerate(zip(axes, level_names)):
        ax.plot(time, full_actual[:, i], label='Actual', linewidth=1.2, color='blue')
        ax.plot(time, full_pred[:, i], label='Predicted', linewidth=1.5,
                linestyle='--', color='red', alpha=0.8)
        ax.axvline(x=split1, color='green', linestyle=':', label='Train/Val split')
        ax.axvline(x=split2, color='orange', linestyle=':', label='Val/Test split')
        ax.set_title(name)
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Level (original units)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle('Level Predictions: Specialised LSTM (delta + integration)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('levels_timeline.png', dpi=150)
    print("Levels timeline plot saved as 'levels_timeline.png'")
    plt.close()
    true_test_abs = test_data[SEQ_LEN:, TARGET_COLS]
    mae_con = np.mean(np.abs(pred_test_abs[:, 0] - true_test_abs[:, 0]))
    mae_reb = np.mean(np.abs(pred_test_abs[:, 1] - true_test_abs[:, 1]))
    print(f"\nTest MAE (original units):")
    print(f"  Drum Level (Con): {mae_con:.4f}")
    print(f"  Sump Level (Reb): {mae_reb:.4f}")
    model.save('lstm_levels_only.keras')
    joblib.dump(scaler, 'scaler_levels.pkl')
    print("\nModel saved as 'lstm_levels_only.keras'")
    print("Scaler saved as 'scaler_levels.pkl'")

if __name__ == "__main__":
    main()





