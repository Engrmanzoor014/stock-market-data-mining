import pandas as pd
import numpy as np
import sqlite3
import ta
import os

DB_PATH = "database/stock_data.db"
STOCKS = ["NVDA", "MSFT", "GOOGL"]

def load_from_db(symbol):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM stock_data WHERE symbol=? ORDER BY timestamp ASC",
        conn, params=(symbol,)
    )
    conn.close()
    return df

def clean_data(df, symbol):
    before = len(df)
    df.drop_duplicates(subset=["timestamp"], inplace=True)
    df.dropna(subset=["open", "close", "high", "low", "volume"], inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    after = len(df)
    print(f"{symbol}: {before} rows → {after} rows after cleaning")
    return df

def add_technical_indicators(df, symbol):
    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()

    macd = ta.trend.MACD(df["close"])
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"] = macd.macd_diff()

    df["ema_20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema_50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
    df["sma_20"] = ta.trend.SMAIndicator(df["close"], window=20).sma_indicator()

    bb = ta.volatility.BollingerBands(df["close"], window=20)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_middle"] = bb.bollinger_mavg()
    df["bb_width"] = df["bb_upper"] - df["bb_lower"]

    df["atr"] = ta.volatility.AverageTrueRange(
        df["high"], df["low"], df["close"], window=14
    ).average_true_range()

    df["volume_sma"] = df["volume"].rolling(window=20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma"]

    print(f"{symbol}: Technical indicators added (RSI, MACD, EMA, Bollinger, ATR)")
    return df

def normalize_prices(df):
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    cols = ["open", "close", "high", "low", "volume"]
    df[[c + "_norm" for c in cols]] = scaler.fit_transform(df[cols])
    return df

def save_processed(df, symbol):
    os.makedirs("data/processed", exist_ok=True)
    path = f"data/processed/{symbol}_processed.csv"
    df.to_csv(path, index=False)
    print(f"{symbol}: Saved to {path}")

def verify_indicators(df, symbol):
    print(f"\n--- {symbol} Sample (last 3 rows) ---")
    cols = ["timestamp", "close", "rsi", "macd", "ema_20", "bb_upper", "bb_lower"]
    print(df[cols].tail(3).to_string(index=False))

def run():
    print("=== Day 2: Preprocessing + Technical Indicators ===\n")
    for symbol in STOCKS:
        df = load_from_db(symbol)
        df = clean_data(df, symbol)
        df = add_technical_indicators(df, symbol)
        df = normalize_prices(df)
        save_processed(df, symbol)
        verify_indicators(df, symbol)
    print("\n=== Day 2 Complete! Processed data ready. ===")

if __name__ == "__main__":
    run()