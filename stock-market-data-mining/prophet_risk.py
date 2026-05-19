import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import warnings
warnings.filterwarnings("ignore")

STOCKS = ["NVDA", "MSFT", "GOOGL"]

def load_processed(symbol):
    df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

# ─────────────────────────────────────────
# 1. PROPHET FORECASTING
# ─────────────────────────────────────────
def run_prophet(df, symbol, periods=30):
    print(f"\n--- Prophet Forecast: {symbol} ---")
    try:
        from prophet import Prophet
    except ImportError:
        print("  Installing prophet...")
        os.system("pip install prophet")
        from prophet import Prophet

    prophet_df = df[["timestamp", "close"]].rename(
        columns={"timestamp": "ds", "close": "y"}
    )

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10
    )
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=periods, freq="B")
    forecast = model.predict(future)

    last_actual = df["close"].iloc[-1]
    last_forecast = forecast["yhat"].iloc[-1]
    forecast_change = ((last_forecast - last_actual) / last_actual) * 100

    print(f"  Current price:     ${last_actual:.2f}")
    print(f"  30-day forecast:   ${last_forecast:.2f}")
    print(f"  Expected change:   {forecast_change:+.2f}%")
    print(f"  Upper bound:       ${forecast['yhat_upper'].iloc[-1]:.2f}")
    print(f"  Lower bound:       ${forecast['yhat_lower'].iloc[-1]:.2f}")

    # Save model
    os.makedirs("models/prophet", exist_ok=True)
    with open(f"models/prophet/{symbol}_prophet.pkl", "wb") as f:
        pickle.dump(model, f)

    return forecast, model, forecast_change

# ─────────────────────────────────────────
# 2. VISUALIZE PROPHET
# ─────────────────────────────────────────
def visualize_prophet(df, forecast, symbol):
    fig = go.Figure()

    # Actual prices
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["close"],
        name="Actual Price",
        line=dict(color="#00bfff", width=2)
    ))

    # Mark forecast start with a scatter point instead
    last_date = df["timestamp"].iloc[-1]
    last_price = df["close"].iloc[-1]
    fig.add_trace(go.Scatter(
        x=[last_date], y=[last_price],
        mode="markers+text",
        name="Forecast Start",
        text=["Forecast Start"],
        textposition="top center",
        marker=dict(color="white", size=10, symbol="diamond")
    ))

    # Confidence interval
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
        y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(255,127,14,0.15)",
        line=dict(color="rgba(255,127,14,0)"),
        name="Confidence Interval"
    ))

    # Mark forecast start
    last_date = df["timestamp"].iloc[-1]
    last_price = df["close"].iloc[-1]
    fig.add_trace(go.Scatter(x=[last_date], y=[last_price], mode="markers+text", name="Forecast Start", text=["Forecast Start"], textposition="top center", marker=dict(color="white", size=10, symbol="diamond")))

    fig.update_layout(
        template="plotly_dark", height=500,
        title=f"{symbol} — Prophet 30-Day Forecast"
    )

    path = f"models/prophet/{symbol}_prophet.html"
    fig.write_html(path)
    print(f"  Chart saved: {path}")

# ─────────────────────────────────────────
# 3. RISK ANALYSIS
# ─────────────────────────────────────────
def calculate_risk(df, symbol):
    print(f"\n--- Risk Analysis: {symbol} ---")

    returns = df["close"].pct_change().dropna()

    # Volatility (annualized)
    daily_vol = returns.std()
    annual_vol = daily_vol * np.sqrt(252)

    # Value at Risk (95% confidence)
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)

    # Maximum Drawdown
    rolling_max = df["close"].cummax()
    drawdown = (df["close"] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    # Sharpe Ratio (assume risk-free rate = 4%)
    risk_free = 0.04 / 252
    sharpe = (returns.mean() - risk_free) / returns.std() * np.sqrt(252)

    # Sortino Ratio (downside deviation only)
    downside = returns[returns < 0].std()
    sortino = (returns.mean() - risk_free) / downside * np.sqrt(252)

    # Beta (vs NVDA as market proxy)
    beta = 1.0  # placeholder

    # Calmar Ratio
    annual_return = returns.mean() * 252
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # Risk Score (0-100, higher = more risky)
    risk_score = min(100, (annual_vol * 100 * 0.5) +
                     (abs(max_drawdown) * 100 * 0.3) +
                     (abs(var_95) * 100 * 0.2))

    metrics = {
        "daily_volatility": daily_vol,
        "annual_volatility": annual_vol,
        "var_95": var_95,
        "var_99": var_99,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "annual_return": annual_return,
        "risk_score": risk_score
    }

    print(f"  Daily Volatility:    {daily_vol:.4f} ({daily_vol*100:.2f}%)")
    print(f"  Annual Volatility:   {annual_vol:.4f} ({annual_vol*100:.2f}%)")
    print(f"  VaR 95%:             {var_95:.4f} ({var_95*100:.2f}%)")
    print(f"  VaR 99%:             {var_99:.4f} ({var_99*100:.2f}%)")
    print(f"  Max Drawdown:        {max_drawdown:.4f} ({max_drawdown*100:.2f}%)")
    print(f"  Sharpe Ratio:        {sharpe:.4f}")
    print(f"  Sortino Ratio:       {sortino:.4f}")
    print(f"  Annual Return:       {annual_return*100:.2f}%")
    print(f"  Risk Score:          {risk_score:.1f}/100")

    return metrics, drawdown

# ─────────────────────────────────────────
# 4. VISUALIZE RISK
# ─────────────────────────────────────────
def visualize_risk(df, drawdown, metrics, symbol):
    fig = make_subplots(rows=2, cols=2,
                        subplot_titles=[
                            "Price + Drawdown",
                            "Daily Returns Distribution",
                            "Rolling Volatility (30d)",
                            "Risk Metrics"
                        ])

    # Price
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["close"],
        name="Price", line=dict(color="#00bfff", width=1.5)
    ), row=1, col=1)

    # Drawdown
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=drawdown * 100,
        name="Drawdown %",
        fill="tozeroy",
        fillcolor="rgba(255,68,68,0.3)",
        line=dict(color="#ff4444", width=1)
    ), row=1, col=1)

    # Returns distribution
    returns = df["close"].pct_change().dropna()
    fig.add_trace(go.Histogram(
        x=returns * 100, nbinsx=50,
        name="Returns",
        marker_color="#00bfff",
        opacity=0.7
    ), row=1, col=2)

    # VaR lines
    fig.add_vline(x=metrics["var_95"] * 100,
                  line_dash="dash", line_color="orange",
                  annotation_text="VaR 95%", row=1, col=2)
    fig.add_vline(x=metrics["var_99"] * 100,
                  line_dash="dash", line_color="red",
                  annotation_text="VaR 99%", row=1, col=2)

    # Rolling volatility
    rolling_vol = returns.rolling(30).std() * np.sqrt(252) * 100
    fig.add_trace(go.Scatter(
        x=df["timestamp"][1:], y=rolling_vol,
        name="Rolling Vol",
        line=dict(color="#ff7f0e", width=1.5)
    ), row=2, col=1)

    # Risk metrics bar
    metric_names = ["Sharpe", "Sortino", "Calmar", "Risk Score/10"]
    metric_vals = [
        metrics["sharpe_ratio"],
        metrics["sortino_ratio"],
        metrics["calmar_ratio"],
        metrics["risk_score"] / 10
    ]
    colors = ["#00ff88" if v > 0 else "#ff4444" for v in metric_vals]
    fig.add_trace(go.Bar(
        x=metric_names, y=metric_vals,
        marker_color=colors,
        name="Metrics"
    ), row=2, col=2)

    fig.update_layout(
        template="plotly_dark", height=700,
        title=f"{symbol} — Risk Analysis Dashboard",
        showlegend=False
    )

    path = f"models/prophet/{symbol}_risk.html"
    fig.write_html(path)
    print(f"  Risk chart saved: {path}")

# ─────────────────────────────────────────
# 5. COMPARISON SUMMARY
# ─────────────────────────────────────────
def risk_comparison(all_metrics, all_forecasts):
    print("\n--- Risk Comparison Summary ---")
    print(f"{'Stock':<8} {'Ann.Vol':>8} {'MaxDD':>8} "
          f"{'Sharpe':>8} {'Risk':>8} {'Forecast':>10}")
    print("-" * 58)
    for symbol in STOCKS:
        m = all_metrics[symbol]
        fc = all_forecasts[symbol]
        print(f"{symbol:<8} "
              f"{m['annual_volatility']*100:>7.1f}% "
              f"{m['max_drawdown']*100:>7.1f}% "
              f"{m['sharpe_ratio']:>8.2f} "
              f"{m['risk_score']:>7.1f} "
              f"{fc:>+9.1f}%")

    # Save comparison chart
    fig = go.Figure()
    symbols = list(all_metrics.keys())
    risk_scores = [all_metrics[s]["risk_score"] for s in symbols]
    sharpes = [all_metrics[s]["sharpe_ratio"] for s in symbols]
    forecasts = [all_forecasts[s] for s in symbols]

    fig.add_trace(go.Bar(
        name="Risk Score",
        x=symbols, y=risk_scores,
        marker_color=["#ff4444", "#ff7f0e", "#00ff88"]
    ))

    fig.update_layout(
        template="plotly_dark", height=400,
        title="Risk Score Comparison — Lower is Safer"
    )
    fig.write_html("models/prophet/risk_comparison.html")
    print("\nComparison chart: models/prophet/risk_comparison.html")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def run():
    print("=== Day 8: Prophet Forecasting + Risk Analysis ===\n")
    all_metrics = {}
    all_forecasts = {}

    for symbol in STOCKS:
        df = load_processed(symbol)

        # Prophet
        forecast, model, forecast_change = run_prophet(df, symbol)
        visualize_prophet(df, forecast, symbol)
        all_forecasts[symbol] = forecast_change

        # Risk
        metrics, drawdown = calculate_risk(df, symbol)
        visualize_risk(df, drawdown, metrics, symbol)
        all_metrics[symbol] = metrics

    risk_comparison(all_metrics, all_forecasts)

    print("\n=== Day 8 Complete! ===")
    print("Open charts:")
    for symbol in STOCKS:
        print(f"  models/prophet/{symbol}_prophet.html")
        print(f"  models/prophet/{symbol}_risk.html")
    print("  models/prophet/risk_comparison.html")

if __name__ == "__main__":
    run()