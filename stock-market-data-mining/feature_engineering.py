import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import sqlite3
import os
import pickle

STOCKS = ["NVDA", "MSFT", "GOOGL"]
DB_PATH = "database/stock_data.db"
SEQ_LENGTH = 60  # LSTM looks back 60 days

def load_processed(symbol):
    df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# ─────────────────────────────────────────
# 1. LOAD SENTIMENT SCORES
# ─────────────────────────────────────────
def load_sentiment(symbol):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT date, AVG(sentiment_score) as sentiment_score
        FROM sentiment_data
        WHERE stock_symbol = ?
        GROUP BY date
    """, conn, params=(symbol,))
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    return df

# ─────────────────────────────────────────
# 2. CREATE LAG FEATURES
# ─────────────────────────────────────────
def add_lag_features(df):
    for lag in [1, 2, 3, 5, 10]:
        df[f"close_lag_{lag}"] = df["close"].shift(lag)
        df[f"volume_lag_{lag}"] = df["volume"].shift(lag)
        df[f"returns_lag_{lag}"] = df["close"].pct_change(lag)

    print(f"  Lag features added: {5 * 3} features")
    return df

# ─────────────────────────────────────────
# 3. ROLLING STATISTICS
# ─────────────────────────────────────────
def add_rolling_features(df):
    for window in [5, 10, 20]:
        df[f"rolling_mean_{window}"] = df["close"].rolling(window).mean()
        df[f"rolling_std_{window}"] = df["close"].rolling(window).std()
        df[f"rolling_max_{window}"] = df["close"].rolling(window).max()
        df[f"rolling_min_{window}"] = df["close"].rolling(window).min()
        df[f"rolling_volume_{window}"] = df["volume"].rolling(window).mean()

    print(f"  Rolling features added: {5 * 3} features")
    return df

# ─────────────────────────────────────────
# 4. PRICE ACTION FEATURES
# ─────────────────────────────────────────
def add_price_action_features(df):
    df["daily_return"] = df["close"].pct_change()
    df["high_low_range"] = df["high"] - df["low"]
    df["open_close_range"] = abs(df["close"] - df["open"])
    df["gap"] = df["open"] - df["close"].shift(1)
    df["price_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 0.001)
    df["above_ema20"] = (df["close"] > df["ema_20"]).astype(int)
    df["above_ema50"] = (df["close"] > df["ema_50"]).astype(int)
    df["macd_positive"] = (df["macd"] > 0).astype(int)
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)
    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_width"] + 0.001)

    print(f"  Price action features added: 11 features")
    return df

# ─────────────────────────────────────────
# 5. TIME FEATURES
# ─────────────────────────────────────────
def add_time_features(df):
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["quarter"] = df["timestamp"].dt.quarter
    df["day_of_month"] = df["timestamp"].dt.day
    df["is_month_start"] = df["timestamp"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["timestamp"].dt.is_month_end.astype(int)
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week.astype(int)

    print(f"  Time features added: 7 features")
    return df

# ─────────────────────────────────────────
# 6. MERGE SENTIMENT
# ─────────────────────────────────────────
def merge_sentiment(df, symbol):
    sentiment_df = load_sentiment(symbol)
    if sentiment_df.empty:
        df["sentiment_score"] = 0.0
        print(f"  No sentiment data found, using 0.0")
        return df

    df["date_only"] = df["timestamp"].dt.date.astype(str)
    sentiment_df["date_only"] = sentiment_df["date"].dt.date.astype(str)
    df = pd.merge(df, sentiment_df[["date_only", "sentiment_score"]],
                  on="date_only", how="left")
    df["sentiment_score"] = df["sentiment_score"].ffill().fillna(0.0)
    df.drop("date_only", axis=1, inplace=True)
    filled = df["sentiment_score"].notna().sum()
    print(f"  Sentiment merged: {filled} rows with sentiment score")
    return df

# ─────────────────────────────────────────
# 7. FINAL FEATURE SELECTION
# ─────────────────────────────────────────
FEATURE_COLUMNS = [
    "close", "open", "high", "low", "volume",
    "rsi", "macd", "macd_signal", "macd_diff",
    "ema_20", "ema_50", "sma_20",
    "bb_upper", "bb_lower", "bb_width", "atr",
    "volume_ratio",
    "close_lag_1", "close_lag_2", "close_lag_3", "close_lag_5", "close_lag_10",
    "returns_lag_1", "returns_lag_2", "returns_lag_3",
    "rolling_mean_5", "rolling_mean_10", "rolling_mean_20",
    "rolling_std_5", "rolling_std_10", "rolling_std_20",
    "rolling_volume_5", "rolling_volume_20",
    "daily_return", "high_low_range", "open_close_range",
    "price_position", "above_ema20", "above_ema50",
    "macd_positive", "bb_position",
    "day_of_week", "month", "quarter",
    "sentiment_score"
]

TARGET_COLUMN = "close"

# ─────────────────────────────────────────
# 8. BUILD LSTM SEQUENCES
# ─────────────────────────────────────────
def build_sequences(data, seq_length=SEQ_LENGTH):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i])
        y.append(data[i, 0])  # index 0 = close price
    return np.array(X), np.array(y)

# ─────────────────────────────────────────
# 9. PREPARE FULL DATASET
# ─────────────────────────────────────────
def prepare_dataset(symbol):
    print(f"\n--- Feature Engineering: {symbol} ---")
    df = load_processed(symbol)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_price_action_features(df)
    df = add_time_features(df)
    df = merge_sentiment(df, symbol)

    # Select only available feature columns
    available = [c for c in FEATURE_COLUMNS if c in df.columns]
    df_features = df[available].copy()

    # Drop rows with NaN (from lag/rolling)
    before = len(df_features)
    df_features.dropna(inplace=True)
    after = len(df_features)
    print(f"  Rows after dropping NaN: {before} → {after}")
    print(f"  Total features: {len(available)}")

    # Scale features
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df_features)

    # Build sequences
    X, y = build_sequences(scaled, SEQ_LENGTH)
    print(f"  Sequences built: X={X.shape}, y={y.shape}")

    # Train/test split (80/20, no shuffle for time series)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"  Train: {X_train.shape} | Test: {X_test.shape}")

    # Save scaler and data
    os.makedirs(f"models/lstm", exist_ok=True)
    with open(f"models/lstm/{symbol}_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    np.save(f"models/lstm/{symbol}_X_train.npy", X_train)
    np.save(f"models/lstm/{symbol}_X_test.npy", X_test)
    np.save(f"models/lstm/{symbol}_y_train.npy", y_train)
    np.save(f"models/lstm/{symbol}_y_test.npy", y_test)

    # Save feature list
    with open(f"models/lstm/{symbol}_features.txt", "w") as f:
        f.write("\n".join(available))

    print(f"  Data saved to models/lstm/{symbol}_*.npy")
    return X_train, X_test, y_train, y_test, scaler, available

# ─────────────────────────────────────────
# 10. SUMMARY
# ─────────────────────────────────────────
def feature_summary(symbol, available):
    print(f"\n  Feature Summary for {symbol}:")
    categories = {
        "Price": ["close", "open", "high", "low"],
        "Volume": ["volume", "volume_ratio"],
        "Indicators": ["rsi", "macd", "ema_20", "ema_50", "bb_upper", "atr"],
        "Lag": [c for c in available if "lag" in c],
        "Rolling": [c for c in available if "rolling" in c],
        "Time": ["day_of_week", "month", "quarter"],
        "Sentiment": ["sentiment_score"]
    }
    for cat, cols in categories.items():
        found = [c for c in cols if c in available]
        print(f"    {cat:<12}: {len(found)} features")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def run():
    print("=== Day 6: Feature Engineering ===\n")
    for symbol in STOCKS:
        X_train, X_test, y_train, y_test, scaler, available = prepare_dataset(symbol)
        feature_summary(symbol, available)

    print("\n=== Day 6 Complete! Features ready for LSTM. ===")
    print("Files saved in models/lstm/")

if __name__ == "__main__":
    run()