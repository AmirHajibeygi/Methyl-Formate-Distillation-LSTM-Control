import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from scipy import stats
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import joblib
import os
FILE_PATH = 'Data.xlsx'
SEQ_LEN = 150
EPOCHS = 45
BATCH_SIZE = 32
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
MODEL_SAVE_PATH = 'lstm_model_enhanced.keras'
SCALER_SAVE_PATH = 'scaler_enhanced.pkl'
PLOT_SAVE_PATH = 'training_history_enhanced.png'
RANDOM_SEED = 45
PREDICT_DELTA = False
USE_BIDIRECTIONAL = True

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
print("TensorFlow version:", tf.__version__)

def load_all_sheets(file_path):
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    print(f"Found sheets: {sheet_names}")
    input_names = [
        'Top Product Valve Pos %',
        'Bottom Product Valve Pos. %',
        'Feed Temp. ( C )',
        'Q Con. (MMcal/h)',
        'Q Reb. (MMcal/h)',
        'Reflux Rate( kg/h)',
        'MEOH in Feed (kmol/hr)',
        'MF in Feed (kmol/hr)',
        'H2 in Feed (kmol/hr)'
    ]
    output_names = [
        'Top Temp. ( C )',
        'Bottom Temp.( C )',
        'Top MF fraction (kg/kg)',
        'Top Press. (bar)'
    ]

    all_data = []
    for sheet in sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet, header=1)
        # Drop columns that are entirely NaN
        df = df.dropna(axis=1, how='all')
        cols = df.columns.tolist()
        input_indices = []
        for name in input_names:
            if name in cols:
                input_indices.append(cols.index(name))
            else:
                for i, col in enumerate(cols):
                    if col.strip() == name.strip():
                        input_indices.append(i)
                        break
                else:
                    raise ValueError(f"Could not find input column: '{name}' in sheet {sheet}")

        output_indices = []
        for name in output_names:
            if name in cols:
                output_indices.append(cols.index(name))
            else:
                for i, col in enumerate(cols):
                    if col.strip() == name.strip():
                        output_indices.append(i)
                        break
                else:
                    raise ValueError(f"Could not find output column: '{name}' in sheet {sheet}")
        selected = df.iloc[:, input_indices + output_indices].values
        all_data.append(selected)

    combined = np.vstack(all_data)
    print(f"Total combined samples: {combined.shape[0]}")
    print(f"Number of features (inputs + outputs): {combined.shape[1]}")
    if combined.shape[1] != 13:
        raise ValueError(f"Expected 13 features, got {combined.shape[1]}. Check column names.")
    return combined


def split_data(data, train_frac, val_frac):
    n = len(data)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return data[:train_end], data[train_end:val_end], data[val_end:]
def create_sequences(data, seq_len, predict_delta=True):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i, :])          
        if predict_delta:
            y.append(data[i, -4:] - data[i-1, -4:])
        else:
            y.append(data[i, -4:])
    return np.array(X), np.array(y)

def build_model(input_shape, use_bidirectional=True):
    model = Sequential()
    if use_bidirectional:
        model.add(Bidirectional(LSTM(256, return_sequences=True), input_shape=input_shape))
    else:
        model.add(LSTM(256, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.3))

    if use_bidirectional:
        model.add(Bidirectional(LSTM(128, return_sequences=False)))
    else:
        model.add(LSTM(128, return_sequences=False))
    model.add(Dropout(0.3))

    model.add(Dense(32, activation='relu'))
    model.add(Dense(4))  # Now only 4 outputs
    model.compile(optimizer=Adam(learning_rate=0.001), loss='huber', metrics=['mae'])
    return model

def predict_next_state(current_measurement, history_buffer,
                       model, scaler, predict_delta=True, seq_len=150):
    scaled_current = scaler.transform(current_measurement.reshape(1, -1)).flatten()
    updated_buffer = np.vstack([history_buffer[1:], scaled_current])
    X_input = updated_buffer.reshape(1, seq_len, 13)

    y_pred_scaled = model.predict(X_input, verbose=0)

    dummy = np.zeros((1, 13))
    dummy[0, 9:13] = y_pred_scaled  
    y_pred_real = scaler.inverse_transform(dummy)[0, 9:13]

    if predict_delta:
        next_state = current_measurement[9:13] + y_pred_real
        return next_state, updated_buffer
    else:
        return y_pred_real, updated_buffer

def plot_scatter(true, pred, title, ax):
    ax.scatter(true, pred, alpha=0.5, s=10)
    lims = [np.min([true.min(), pred.min()]), np.max([true.max(), pred.max()])]
    ax.plot(lims, lims, 'r--', linewidth=1, label='Ideal')
    mae = np.mean(np.abs(true - pred))
    r2 = 1 - np.sum((true - pred)**2) / np.sum((true - np.mean(true))**2)
    ax.set_xlabel('Actual')
    ax.set_ylabel('Predicted')
    ax.set_title(f'{title}\nMAE={mae:.4f}, R²={r2:.4f}')
    ax.grid(True, alpha=0.3)
    ax.legend()

def plot_residuals(residuals, title, ax):
    ax.plot(residuals, alpha=0.7, linewidth=0.8)
    ax.axhline(0, color='k', linestyle='--', linewidth=0.5)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Residual')
    ax.set_title(f'{title} - Residuals')
    ax.grid(True, alpha=0.3)

def plot_residual_dist(residuals, title, ax):
    sns.histplot(residuals, kde=True, ax=ax[0], color='blue', stat='density', bins=30)
    ax[0].set_title(f'{title} - Residual Distribution')
    ax[0].set_xlabel('Residual')
    ax[0].set_ylabel('Density')
    ax[0].grid(True, alpha=0.3)
    stats.probplot(residuals, dist="norm", plot=ax[1])
    ax[1].set_title(f'{title} - Q-Q Plot')
    ax[1].grid(True, alpha=0.3)

def plot_error_metrics(mae_list, rmse_list, mape_list, output_names, ax):
    x = np.arange(len(output_names))
    width = 0.25
    ax.bar(x - width, mae_list, width, label='MAE')
    ax.bar(x, rmse_list, width, label='RMSE')
    ax.bar(x + width, mape_list, width, label='MAPE (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(output_names, rotation=45, ha='right')
    ax.set_ylabel('Error')
    ax.set_title('Error Metrics per Output')
    ax.legend()
    ax.grid(True, alpha=0.3)

def plot_autocorrelation(residuals, title, ax, max_lag=20):
    from statsmodels.graphics.tsaplots import plot_acf
    plot_acf(residuals, ax=ax, lags=max_lag, zero=False)
    ax.set_title(f'{title} - Autocorrelation')
    ax.grid(True, alpha=0.3)

def main():
    print("Loading data...")
    data = load_all_sheets(FILE_PATH)

    print("Splitting data chronologically...")
    train_data, val_data, test_data = split_data(data, TRAIN_RATIO, VAL_RATIO)
    print(f"Train: {train_data.shape[0]}, Val: {val_data.shape[0]}, Test: {test_data.shape[0]}")

    print("Scaling data...")
    scaler = StandardScaler()
    scaler.fit(train_data)
    train_scaled = scaler.transform(train_data)
    val_scaled = scaler.transform(val_data)
    test_scaled = scaler.transform(test_data)

    print(f"Creating sequences (delta = {PREDICT_DELTA})...")
    X_train, y_train = create_sequences(train_scaled, SEQ_LEN, PREDICT_DELTA)
    X_val, y_val = create_sequences(val_scaled, SEQ_LEN, PREDICT_DELTA)
    X_test, y_test = create_sequences(test_scaled, SEQ_LEN, PREDICT_DELTA)
    print(f"Train sequences: {X_train.shape}")
    print(f"Val sequences:   {X_val.shape}")
    print(f"Test sequences:  {X_test.shape}")

    print("Building model...")
    model = build_model((SEQ_LEN, 13), use_bidirectional=USE_BIDIRECTIONAL)
    model.summary()

    print("Training model...")
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(buffer_size=len(X_train)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
    val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=[early_stop, lr_scheduler],
        verbose=1
    )

    print("\nEvaluating on test set...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss (Huber): {test_loss:.6f}")
    print(f"Test MAE:          {test_mae:.6f}")
    y_pred_all = model.predict(X_test, verbose=0)
    y_true_all = y_test
    output_names = ['Top Temp', 'Bottom Temp', 'MF Cons', 'Top Press']

    print("\nPer-output MAE (scaled units):")
    for i, name in enumerate(output_names):
        mae_i = np.mean(np.abs(y_pred_all[:, i] - y_true_all[:, i]))
        print(f"  {name}: {mae_i:.6f}")
    print("\n" + "="*60)
    print("EVALUATION IN ORIGINAL UNITS")
    print("="*60)

    n_test_samples = y_true_all.shape[0]
    dummy_pred = np.zeros((n_test_samples, 13))
    dummy_true = np.zeros((n_test_samples, 13))
    dummy_pred[:, 9:13] = y_pred_all
    dummy_true[:, 9:13] = y_true_all

    pred_orig = scaler.inverse_transform(dummy_pred)[:, 9:13]
    true_orig = scaler.inverse_transform(dummy_true)[:, 9:13]

    print("\nPer-output metrics (original units):")
    print(f"{'Variable':<15} {'MAE':<12} {'RMSE':<12} {'MAPE (%)':<10}")
    print("-" * 55)

    mae_list, rmse_list, mape_list = [], [], []
    for i, name in enumerate(output_names):
        pred_i = pred_orig[:, i]
        true_i = true_orig[:, i]
        mae_i = np.mean(np.abs(pred_i - true_i))
        rmse_i = np.sqrt(np.mean((pred_i - true_i)**2))
        eps = 1e-8
        mape_i = np.mean(np.abs((pred_i - true_i) / (true_i + eps))) * 100
        mae_list.append(mae_i)
        rmse_list.append(rmse_i)
        mape_list.append(mape_i)
        print(f"{name:<15} {mae_i:<12.4f} {rmse_i:<12.4f} {mape_i:<10.2f}")

    overall_mae = np.mean(mae_list)
    overall_rmse = np.mean(rmse_list)
    overall_mape = np.mean(mape_list)
    print("-" * 55)
    print(f"{'Overall (avg)':<15} {overall_mae:<12.4f} {overall_rmse:<12.4f} {overall_mape:<10.2f}")
    print("\nNote: Overall averages aggregate across outputs with different units; interpret with caution.")
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title('Loss (Huber)')
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.legend()
    plt.title('MAE')
    plt.tight_layout()
    plt.savefig(PLOT_SAVE_PATH)
    print(f"\nTraining history plot saved as '{PLOT_SAVE_PATH}'")
    plt.close()
    print("\nGenerating full timeline plot with predictions on validation/test")

    train_len = train_data.shape[0]
    val_len = val_data.shape[0]
    test_len = test_data.shape[0]
    val_start_idx = train_len
    test_start_idx = train_len + val_len

    y_pred_val_scaled = model.predict(X_val, verbose=0)
    y_pred_test_scaled = model.predict(X_test, verbose=0)

    if PREDICT_DELTA:
        def reconstruct_from_deltas(scaled_deltas, initial_abs_raw, scaler):
            dummy_delta = np.zeros((scaled_deltas.shape[0], 13))
            dummy_delta[:, 9:13] = scaled_deltas
            deltas_orig = scaler.inverse_transform(dummy_delta)[:, 9:13]
            abs_vals = np.zeros_like(deltas_orig)
            abs_vals[0] = initial_abs_raw + deltas_orig[0]
            for i in range(1, len(deltas_orig)):
                abs_vals[i] = abs_vals[i-1] + deltas_orig[i]
            return abs_vals

        init_val_raw = val_data[SEQ_LEN-1, 9:13]
        pred_val_abs = reconstruct_from_deltas(y_pred_val_scaled, init_val_raw, scaler)
        init_test_raw = test_data[SEQ_LEN-1, 9:13]
        pred_test_abs = reconstruct_from_deltas(y_pred_test_scaled, init_test_raw, scaler)
    else:
        dummy_val = np.zeros((y_pred_val_scaled.shape[0], 13))
        dummy_val[:, 9:13] = y_pred_val_scaled
        pred_val_abs = scaler.inverse_transform(dummy_val)[:, 9:13]
        dummy_test = np.zeros((y_pred_test_scaled.shape[0], 13))
        dummy_test[:, 9:13] = y_pred_test_scaled
        pred_test_abs = scaler.inverse_transform(dummy_test)[:, 9:13]

    full_actual = data[:, 9:13]
    full_pred = np.full_like(full_actual, np.nan, dtype=np.float64)

    val_pred_start = val_start_idx + SEQ_LEN
    val_pred_end = val_pred_start + len(pred_val_abs)
    if val_pred_end <= len(full_pred):
        full_pred[val_pred_start:val_pred_end, :] = pred_val_abs

    test_pred_start = test_start_idx + SEQ_LEN
    test_pred_end = test_pred_start + len(pred_test_abs)
    if test_pred_end <= len(full_pred):
        full_pred[test_pred_start:test_pred_end, :] = pred_test_abs

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    time_axis = np.arange(len(full_actual))

    for i, (name, ax) in enumerate(zip(output_names, axes)):
        ax.plot(time_axis, full_actual[:, i], label='Actual', linewidth=1.2, color='blue')
        ax.plot(time_axis, full_pred[:, i], label='Predicted', linewidth=1.5,
                linestyle='--', color='red', alpha=0.8)
        ax.axvline(x=val_start_idx, color='green', linestyle=':', linewidth=1.5,
                   label='Train/Val split')
        ax.axvline(x=test_start_idx, color='orange', linestyle=':', linewidth=1.5,
                   label='Val/Test split')
        ax.set_title(f'{name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Value (Original Units)')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

    plt.suptitle('LSTM Digital Twin: Full Timeline with Validation & Test Predictions',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    full_plot_path = 'full_timeline_predictions.png'
    plt.savefig(full_plot_path, dpi=150, bbox_inches='tight')
    print(f"Full timeline plot saved as '{full_plot_path}'")
    plt.close()
    print("\nGenerating additional diagnostic plots...")
    residuals = pred_orig - true_orig

    fig_scatter, axes_scatter = plt.subplots(2, 2, figsize=(12, 10))
    axes_scatter = axes_scatter.flatten()
    for i, name in enumerate(output_names):
        plot_scatter(true_orig[:, i], pred_orig[:, i], name, axes_scatter[i])
    fig_scatter.tight_layout()
    fig_scatter.savefig('scatter_plots.png', dpi=150, bbox_inches='tight')
    print("Scatter plots saved as 'scatter_plots.png'")
    plt.close(fig_scatter)

    fig_resid_ts, axes_resid_ts = plt.subplots(2, 2, figsize=(12, 10))
    axes_resid_ts = axes_resid_ts.flatten()
    for i, name in enumerate(output_names):
        plot_residuals(residuals[:, i], name, axes_resid_ts[i])
    fig_resid_ts.tight_layout()
    fig_resid_ts.savefig('residual_time_series.png', dpi=150, bbox_inches='tight')
    print("Residual time series saved as 'residual_time_series.png'")
    plt.close(fig_resid_ts)
    fig_dist, axes_dist = plt.subplots(4, 2, figsize=(12, 16))
    for i, name in enumerate(output_names):
        plot_residual_dist(residuals[:, i], name, [axes_dist[i, 0], axes_dist[i, 1]])
    fig_dist.tight_layout()
    fig_dist.savefig('residual_distribution.png', dpi=150, bbox_inches='tight')
    print("Residual distribution plots saved as 'residual_distribution.png'")
    plt.close(fig_dist)
    fig_acf, axes_acf = plt.subplots(2, 2, figsize=(12, 10))
    axes_acf = axes_acf.flatten()
    for i, name in enumerate(output_names):
        plot_autocorrelation(residuals[:, i], name, axes_acf[i], max_lag=20)
    fig_acf.tight_layout()
    fig_acf.savefig('autocorrelation.png', dpi=150, bbox_inches='tight')
    print("Autocorrelation plots saved as 'autocorrelation.png'")
    plt.close(fig_acf)
    fig_err, ax_err = plt.subplots(figsize=(10, 6))
    plot_error_metrics(mae_list, rmse_list, mape_list, output_names, ax_err)
    fig_err.tight_layout()
    fig_err.savefig('error_metrics_bar.png', dpi=150, bbox_inches='tight')
    print("Error metrics bar chart saved as 'error_metrics_bar.png'")
    plt.close(fig_err)

    print("Saving model and scaler...")
    model.save(MODEL_SAVE_PATH)
    joblib.dump(scaler, SCALER_SAVE_PATH)
    print(f"Model saved to  : {MODEL_SAVE_PATH}")
    print(f"Scaler saved to : {SCALER_SAVE_PATH}")
    sample_idx = 0
    current_raw = test_data[sample_idx + SEQ_LEN]
    history_buffer = test_scaled[sample_idx:sample_idx + SEQ_LEN, :]

    y_pred, _ = predict_next_state(current_raw, history_buffer, model, scaler,
                                   predict_delta=PREDICT_DELTA, seq_len=SEQ_LEN)
    actual = test_data[sample_idx + SEQ_LEN + 1, 9:13]

    print("\nSample prediction (first test sequence):")
    print(f"Predicted: {y_pred}")
    print(f"Actual   : {actual}")
    mae_sample = np.mean(np.abs(y_pred - actual))
    print(f"MAE (raw) : {mae_sample:.6f}")

    print("\nPer-output percentage errors for this sample:")
    for i, name in enumerate(output_names):
        err_pct = np.abs(y_pred[i] - actual[i]) / (abs(actual[i]) + 1e-8) * 100
        print(f"  {name}: {err_pct:.2f}%")

    print("\nTraining complete. Enhanced model ready for deployment.")


if __name__ == "__main__":
    main()