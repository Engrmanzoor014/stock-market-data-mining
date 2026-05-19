import yfinance as yf
import pandas as pd
import sqlite3
import os
from datetime import datetime

DB_PATH = "database/stock_data.db"
STOCKS = ["NVDA", "MSFT", "GOOGL"]

def create_database():
    os.makedirs("database", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS stock_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            open REAL,
            close REAL,
            high REAL,
            low REAL,
            volume INTEGER,
            timestamp TEXT,
            UNIQUE(symbol, timestamp)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            headline TEXT,
            sentiment_score REAL,
            stock_symbol TEXT,
            date TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_symbol TEXT,
            predicted_price REAL,
            confidence REAL,
            prediction_date TEXT
        )
    """)

    conn.commit()
    conn.close()
    print("Database and tables created successfully.")

def fetch_stock_data(symbol, period="2y"):
    print(f"Fetching data for {symbol}...")
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    df.reset_index(inplace=True)
    df = df[["Date", "Open", "Close", "High", "Low", "Volume"]]
    df.columns = ["timestamp", "open", "close", "high", "low", "volume"]
    df["timestamp"] = df["timestamp"].astype(str).str[:10]
    df["symbol"] = symbol
    return df

def save_to_database(df, symbol):
    conn = sqlite3.connect(DB_PATH)
    saved = 0
    skipped = 0
    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT OR IGNORE INTO stock_data 
                (symbol, open, close, high, low, volume, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (symbol, row["open"], row["close"], row["high"],
                  row["low"], row["volume"], row["timestamp"]))
            saved += 1
        except Exception as e:
            skipped += 1
    conn.commit()
    conn.close()
    print(f"{symbol}: {saved} rows saved, {skipped} skipped.")

def save_raw_csv(df, symbol):
    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/{symbol}_raw.csv"
    df.to_csv(path, index=False)
    print(f"Raw CSV saved: {path}")

def verify_database():
    conn = sqlite3.connect(DB_PATH)
    print("\n--- Database Verification ---")
    for symbol in STOCKS:
        count = conn.execute(
            "SELECT COUNT(*) FROM stock_data WHERE symbol=?", (symbol,)
        ).fetchone()[0]
        latest = conn.execute(
            "SELECT timestamp FROM stock_data WHERE symbol=? ORDER BY timestamp DESC LIMIT 1",
            (symbol,)
        ).fetchone()
        print(f"{symbol}: {count} rows | Latest: {latest[0] if latest else 'N/A'}")
    conn.close()

def run():
    print("=== Day 1: Data Collection Started ===\n")
    create_database()
    for symbol in STOCKS:
        df = fetch_stock_data(symbol)
        save_raw_csv(df, symbol)
        save_to_database(df, symbol)
    verify_database()
    print("\n=== Day 1 Complete! Database is ready. ===")

if __name__ == "__main__":
    run()