import numpy as np
import pandas as pd
import pickle
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

STOCKS = ["NVDA", "MSFT", "GOOGL"]
SEQ_LENGTH = 60

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
def load_data(symbol):
    X_train = np.load(f"models/lstm/{symbol}_X_train.npy")
    X_test  = np.load(f"models/lstm/{symbol}_X_test.npy")
    y_train = np.load(f"models/lstm/{symbol}_y_train.npy")
    y_test  = np.load(f"models/lstm/{symbol}_y_test.npy")
    with open(f"models/lstm/{symbol}_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    print(f"  Loaded: X_train={X_train.shape} X_test={X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler

# ─────────────────────────────────────────
# 2. BUILD LSTM MODEL
# ─────────────────────────────────────────
def build_model(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        BatchNormalization(),

        LSTM(64, return_sequences=True),
        Dropout(0.2),
        BatchNormalization(),

        LSTM(32, return_sequences=False),
        Dropout(0.2),

        Dense(32, activation="relu"),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="huber",
        metrics=["mae"]
    )
    return model

# ─────────────────────────────────────────
# 3. TRAIN MODEL
# ─────────────────────────────────────────
def train_model(symbol, X_train, X_test, y_train, y_test):
    print(f"  Building model for {symbol}...")
    model = build_model((X_train.shape[1], X_train.shape[2]))
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=5, verbose=1),
        ModelCheckpoint(f"models/lstm/{symbol}_best_model.keras",
                        save_best_only=True, verbose=0)
    ]

    print(f"  Training {symbol} LSTM...")
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1
    )

    model.save(f"models/lstm/{symbol}_model.keras")
    print(f"  Model saved: models/lstm/{symbol}_model.keras")
    return model, history

# ─────────────────────────────────────────
# 4. EVALUATE MODEL
# ─────────────────────────────────────────
def evaluate_model(model, X_test, y_test, scaler, symbol):
    print(f"\n  Evaluating {symbol}...")
    y_pred_scaled = model.predict(X_test, verbose=0)

    # Inverse transform — only close price (index 0)
    def inverse_transform(values, scaler):
        dummy = np.zeros((len(values), scaler.n_features_in_))
        dummy[:, 0] = values.flatten()
        return scaler.inverse_transform(dummy)[:, 0]

    y_pred = inverse_transform(y_pred_scaled, scaler)
    y_actual = inverse_transform(y_test, scaler)

    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    mae  = mean_absolute_error(y_actual, y_pred)
    r2   = r2_score(y_actual, y_pred)
    mape = np.mean(np.abs((y_actual - y_pred) / y_actual)) * 100

    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")
    print(f"  MAPE : {mape:.2f}%")

    return y_pred, y_actual, {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}

# ─────────────────────────────────────────
# 5. PREDICT NEXT 30 DAYS
# ─────────────────────────────────────────
def predict_future(model, X_test, scaler, days=30):
    last_sequence = X_test[-1].copy()
    predictions = []

    for _ in range(days):
        pred = model.predict(last_sequence.reshape(1, SEQ_LENGTH, -1), verbose=0)
        predictions.append(pred[0, 0])
        new_row = last_sequence[-1].copy()
        new_row[0] = pred[0, 0]
        last_sequence = np.vstack([last_sequence[1:], new_row])

    dummy = np.zeros((len(predictions), scaler.n_features_in_))
    dummy[:, 0] = predictions
    future_prices = scaler.inverse_transform(dummy)[:, 0]
    return future_prices

# ─────────────────────────────────────────
# 6. VISUALIZE RESULTS
# ─────────────────────────────────────────
def visualize_results(symbol, y_actual, y_pred, future_prices, metrics, history):
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=[
                            f"{symbol} — Actual vs Predicted",
                            f"{symbol} — Next 30 Day Forecast",
                            "Training Loss",
                            "Model Metrics"
                        ])

    # Actual vs Predicted
    fig.add_trace(go.Scatter(y=y_actual, name="Actual",
                             line=dict(color="#00bfff", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(y=y_pred, name="Predicted",
                             line=dict(color="#ff7f0e", width=2,
                                       dash="dash")), row=1, col=1)

    # Future forecast
    future_x = list(range(len(y_actual), len(y_actual) + len(future_prices)))
    fig.add_trace(go.Scatter(y=y_actual, name="Historical",
                             line=dict(color="#00bfff")), row=1, col=2)
    fig.add_trace(go.Scatter(x=future_x, y=future_prices,
                             name="Forecast",
                             line=dict(color="#00ff88", width=2,
                                       dash="dot")), row=1, col=2)

    # Training loss
    fig.add_trace(go.Scatter(y=history.history["loss"],
                             name="Train Loss",
                             line=dict(color="#ff4444")), row=2, col=1)
    fig.add_trace(go.Scatter(y=history.history["val_loss"],
                             name="Val Loss",
                             line=dict(color="#aaaaaa")), row=2, col=1)

    # Metrics bar chart
    metric_names = ["RMSE", "MAE", "R²", "MAPE%"]
    metric_vals  = [metrics["rmse"], metrics["mae"],
                    metrics["r2"], metrics["mape"]]
    fig.add_trace(go.Bar(x=metric_names, y=metric_vals,
                         marker_color=["#00bfff", "#ff7f0e",
                                       "#00ff88", "#ff4444"]), row=2, col=2)

    fig.update_layout(template="plotly_dark", height=700,
                      title=f"{symbol} — LSTM Prediction Results")
    path = f"models/lstm/{symbol}_results.html"
    fig.write_html(path)
    print(f"  Chart saved: {path}")

# ─────────────────────────────────────────
# 7. SUMMARY TABLE
# ─────────────────────────────────────────
def print_summary(all_metrics):
    print("\n--- LSTM Model Performance Summary ---")
    print(f"{'Stock':<8} {'RMSE':>8} {'MAE':>8} {'R²':>8} {'MAPE%':>8}")
    print("-" * 40)
    for symbol, m in all_metrics.items():
        print(f"{symbol:<8} {m['rmse']:>8.2f} {m['mae']:>8.2f} "
              f"{m['r2']:>8.4f} {m['mape']:>8.2f}%")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def run():
    print("=== Day 7: LSTM Model Training ===\n")
    print("This will take 5-10 minutes. Please wait...\n")
    all_metrics = {}

    for symbol in STOCKS:
        print(f"\n{'='*40}")
        print(f"Training: {symbol}")
        print(f"{'='*40}")

        X_train, X_test, y_train, y_test, scaler = load_data(symbol)
        model, history = train_model(symbol, X_train, X_test, y_train, y_test)
        y_pred, y_actual, metrics = evaluate_model(model, X_test,
                                                    y_test, scaler, symbol)
        future_prices = predict_future(model, X_test, scaler, days=30)

        print(f"\n  30-Day Price Forecast for {symbol}:")
        print(f"  Current price range in test: "
              f"${y_actual[-1]:.2f}")
        print(f"  Predicted day 30: ${future_prices[-1]:.2f}")

        visualize_results(symbol, y_actual, y_pred,
                          future_prices, metrics, history)
        all_metrics[symbol] = metrics

    print_summary(all_metrics)
    print("\n=== Day 7 Complete! LSTM models trained. ===")
    print("Open charts:")
    for symbol in STOCKS:
        print(f"  models/lstm/{symbol}_results.html")

if __name__ == "__main__":
    run()