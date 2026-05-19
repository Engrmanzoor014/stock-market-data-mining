import pandas as pd
import numpy as np
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

STOCKS = ["NVDA", "MSFT", "GOOGL"]
os.makedirs("data/processed", exist_ok=True)

def load_processed(symbol):
    df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def mine_trends(df, symbol):
    print(f"\n--- Trend Mining: {symbol} ---")
    df["trend"] = "Neutral"
    df.loc[df["close"] > df["ema_20"], "trend"] = "Bullish"
    df.loc[df["close"] < df["ema_20"], "trend"] = "Bearish"
    counts = df["trend"].value_counts()
    print(counts.to_string())
    last = df.iloc[-1]
    print(f"Current trend: {last['trend']} | Close: {last['close']:.2f} | EMA20: {last['ema_20']:.2f}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["close"], name="Close Price", line=dict(color="#00bfff", width=1.5)))
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema_20"], name="EMA 20", line=dict(color="#ff7f0e", width=1, dash="dash")))
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema_50"], name="EMA 50", line=dict(color="#ff0066", width=1, dash="dot")))
    fig.update_layout(title=f"{symbol} - Trend Mining", template="plotly_dark", height=400)
    fig.write_html(f"data/processed/{symbol}_trend.html")
    print(f"Chart saved: data/processed/{symbol}_trend.html")
    return df

def mine_correlations(dfs):
    print("\n--- Correlation Mining ---")
    prices = pd.DataFrame({s: dfs[s]["close"].values for s in STOCKS})
    corr = prices.corr()
    print(corr.round(3).to_string())
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu", title="Stock Price Correlation Matrix")
    fig.update_layout(template="plotly_dark", height=400)
    fig.write_html("data/processed/correlation_matrix.html")
    print("Correlation matrix saved.")
    for symbol in STOCKS:
        df = dfs[symbol]
        vc = df["close"].corr(df["volume"])
        print(f"{symbol} price-volume correlation: {vc:.3f}")

def detect_anomalies(df, symbol):
    print(f"\n--- Anomaly Detection: {symbol} ---")
    df["returns"] = df["close"].pct_change()
    df["z_score"] = (df["returns"] - df["returns"].mean()) / df["returns"].std()
    anomalies = df[df["z_score"].abs() > 2.5].copy()
    print(f"Anomalies found: {len(anomalies)}")
    if not anomalies.empty:
        print(anomalies[["timestamp", "close", "returns", "z_score"]].tail(5).to_string(index=False))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["close"], name="Close", line=dict(color="#00bfff", width=1)))
    fig.add_trace(go.Scatter(x=anomalies["timestamp"], y=anomalies["close"], mode="markers", name="Anomaly", marker=dict(color="red", size=8, symbol="x")))
    fig.update_layout(title=f"{symbol} - Anomaly Detection", template="plotly_dark", height=400)
    fig.write_html(f"data/processed/{symbol}_anomalies.html")
    print(f"Anomaly chart saved.")
    return df

def mine_patterns(df, symbol):
    print(f"\n--- Pattern Mining: {symbol} ---")
    df["rsi_signal"] = "Neutral"
    df.loc[df["rsi"] > 70, "rsi_signal"] = "Overbought"
    df.loc[df["rsi"] < 30, "rsi_signal"] = "Oversold"
    ob = len(df[df["rsi_signal"] == "Overbought"])
    os_ = len(df[df["rsi_signal"] == "Oversold"])
    print(f"Overbought signals: {ob} | Oversold signals: {os_}")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["Close Price", "RSI"])
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["close"], name="Close", line=dict(color="#00bfff")), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["rsi"], name="RSI", line=dict(color="#ff7f0e")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    fig.update_layout(title=f"{symbol} - RSI Pattern Mining", template="plotly_dark", height=500)
    fig.write_html(f"data/processed/{symbol}_rsi_patterns.html")
    print(f"RSI chart saved.")
    return df

def mine_momentum(df, symbol):
    print(f"\n--- Momentum Mining: {symbol} ---")
    df["momentum_10"] = df["close"] - df["close"].shift(10)
    df["momentum_20"] = df["close"] - df["close"].shift(20)
    last = df.iloc[-1]
    print(f"10-day momentum: {last['momentum_10']:.2f}")
    print(f"20-day momentum: {last['momentum_20']:.2f}")
    direction = "Positive" if last["momentum_10"] > 0 else "Negative"
    print(f"Short-term momentum direction: {direction}")
    return df

def run():
    print("=== Day 3: Exploratory Data Mining ===")
    dfs = {}
    for symbol in STOCKS:
        df = load_processed(symbol)
        df = mine_trends(df, symbol)
        df = detect_anomalies(df, symbol)
        df = mine_patterns(df, symbol)
        df = mine_momentum(df, symbol)
        dfs[symbol] = df
    mine_correlations(dfs)
    print("\n=== Day 3 Complete! Mining results saved. ===")
    print("Open these files in your browser to see charts:")
    for symbol in STOCKS:
        print(f"  data/processed/{symbol}_trend.html")
        print(f"  data/processed/{symbol}_anomalies.html")
        print(f"  data/processed/{symbol}_rsi_patterns.html")
    print("  data/processed/correlation_matrix.html")

if __name__ == "__main__":
    run()