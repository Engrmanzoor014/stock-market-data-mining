import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

STOCKS = ["NVDA", "MSFT", "GOOGL"]

def load_processed(symbol):
    df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

# ─────────────────────────────────────────
# 1. CANDLESTICK PATTERN DETECTION
# ─────────────────────────────────────────
def detect_patterns(df, symbol):
    print(f"\n--- Candlestick Pattern Mining: {symbol} ---")

    # Doji — open and close are almost equal
    df["doji"] = abs(df["close"] - df["open"]) <= (0.001 * df["open"])

    # Hammer — small body at top, long lower shadow
    df["body"] = abs(df["close"] - df["open"])
    df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["hammer"] = (
        (df["lower_shadow"] >= 2 * df["body"]) &
        (df["upper_shadow"] <= 0.1 * df["body"] + 0.001) &
        (df["body"] > 0)
    )

    # Bullish Engulfing — current green candle engulfs previous red candle
    df["bullish_engulfing"] = (
        (df["close"] > df["open"]) &
        (df["close"].shift(1) < df["open"].shift(1)) &
        (df["close"] > df["open"].shift(1)) &
        (df["open"] < df["close"].shift(1))
    )

    # Bearish Engulfing — current red candle engulfs previous green candle
    df["bearish_engulfing"] = (
        (df["close"] < df["open"]) &
        (df["close"].shift(1) > df["open"].shift(1)) &
        (df["close"] < df["open"].shift(1)) &
        (df["open"] > df["close"].shift(1))
    )

    # Morning Star — 3 candle bullish reversal pattern
    df["morning_star"] = (
        (df["close"].shift(2) < df["open"].shift(2)) &
        (abs(df["close"].shift(1) - df["open"].shift(1)) < df["body"].shift(2) * 0.3) &
        (df["close"] > df["open"]) &
        (df["close"] > (df["open"].shift(2) + df["close"].shift(2)) / 2)
    )

    # Shooting Star — bearish reversal
    df["shooting_star"] = (
        (df["upper_shadow"] >= 2 * df["body"]) &
        (df["lower_shadow"] <= 0.1 * df["body"] + 0.001) &
        (df["body"] > 0)
    )

    # Print summary
    patterns = ["doji", "hammer", "bullish_engulfing",
                "bearish_engulfing", "morning_star", "shooting_star"]
    print(f"{'Pattern':<25} {'Count':>6}")
    print("-" * 33)
    for p in patterns:
        count = df[p].sum()
        print(f"{p:<25} {count:>6}")

    return df, patterns

# ─────────────────────────────────────────
# 2. VISUALIZE CANDLESTICK WITH PATTERNS
# ─────────────────────────────────────────
def visualize_patterns(df, symbol, patterns):
    last_90 = df.tail(90).copy()

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3],
                        subplot_titles=[f"{symbol} Candlestick + Patterns",
                                        "Volume"])

    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=last_90["timestamp"],
        open=last_90["open"],
        high=last_90["high"],
        low=last_90["low"],
        close=last_90["close"],
        name="Price",
        increasing_line_color="#00ff88",
        decreasing_line_color="#ff4444"
    ), row=1, col=1)

    # Bollinger Bands
    fig.add_trace(go.Scatter(x=last_90["timestamp"], y=last_90["bb_upper"],
                             name="BB Upper", line=dict(color="#aaaaaa", width=1, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=last_90["timestamp"], y=last_90["bb_lower"],
                             name="BB Lower", line=dict(color="#aaaaaa", width=1, dash="dash"),
                             fill="tonexty", fillcolor="rgba(150,150,150,0.1)"), row=1, col=1)

    # Pattern markers
    colors = {
        "doji": ("purple", "circle"),
        "hammer": ("lime", "triangle-up"),
        "bullish_engulfing": ("cyan", "star"),
        "bearish_engulfing": ("red", "star"),
        "morning_star": ("gold", "diamond"),
        "shooting_star": ("orange", "triangle-down")
    }

    for pattern, (color, symbol_marker) in colors.items():
        hits = last_90[last_90[pattern] == True]
        if not hits.empty:
            fig.add_trace(go.Scatter(
                x=hits["timestamp"],
                y=hits["high"] * 1.02,
                mode="markers",
                name=pattern.replace("_", " ").title(),
                marker=dict(color=color, size=10, symbol=symbol_marker)
            ), row=1, col=1)

    # Volume bars
    colors_vol = ["#00ff88" if c >= o else "#ff4444"
                  for c, o in zip(last_90["close"], last_90["open"])]
    fig.add_trace(go.Bar(x=last_90["timestamp"], y=last_90["volume"],
                         name="Volume", marker_color=colors_vol), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=700,
        xaxis_rangeslider_visible=False,
        title=f"{symbol} - Candlestick Pattern Mining (Last 90 Days)"
    )

    path = f"data/processed/{symbol}_candlestick.html"
    fig.write_html(path)
    print(f"Chart saved: {path}")

# ─────────────────────────────────────────
# 3. PATTERN SUMMARY TABLE
# ─────────────────────────────────────────
def pattern_summary(dfs, patterns):
    print("\n--- Pattern Summary Across All Stocks ---")
    print(f"{'Pattern':<25}", end="")
    for s in STOCKS:
        print(f"{s:>8}", end="")
    print()
    print("-" * 50)
    for p in patterns:
        print(f"{p:<25}", end="")
        for s in STOCKS:
            print(f"{dfs[s][p].sum():>8}", end="")
        print()

# ─────────────────────────────────────────
# 4. RECENT SIGNALS
# ─────────────────────────────────────────
def recent_signals(df, symbol, patterns):
    print(f"\n--- Recent Pattern Signals: {symbol} (Last 30 days) ---")
    last_30 = df.tail(30)
    found = False
    for p in patterns:
        hits = last_30[last_30[p] == True]
        if not hits.empty:
            for _, row in hits.iterrows():
                print(f"  {row['timestamp'].date()} | {p.replace('_',' ').title()} | Close: {row['close']:.2f}")
            found = True
    if not found:
        print("  No strong patterns in last 30 days")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def run():
    print("=== Day 4: Candlestick Pattern Mining ===")
    dfs = {}
    for symbol in STOCKS:
        df = load_processed(symbol)
        df, patterns = detect_patterns(df, symbol)
        visualize_patterns(df, symbol, patterns)
        recent_signals(df, symbol, patterns)
        dfs[symbol] = df

    pattern_summary(dfs, patterns)
    print("\n=== Day 4 Complete! Open charts in browser: ===")
    for symbol in STOCKS:
        print(f"  data/processed/{symbol}_candlestick.html")

if __name__ == "__main__":
    run()