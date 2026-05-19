import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Financial Data Mining System",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stMetric {
        background: linear-gradient(135deg, #1e2130, #252836);
        border: 1px solid #2d3147;
        border-radius: 12px;
        padding: 16px;
    }
    .stMetric label { color: #8892b0 !important; font-size: 13px !important; }
    .stMetric [data-testid="stMetricValue"] {
        color: #ccd6f6 !important;
        font-size: 24px !important;
        font-weight: 700 !important;
    }
    .stMetric [data-testid="stMetricDelta"] { font-size: 13px !important; }
    .sidebar .sidebar-content { background-color: #0e1117; }
    h1, h2, h3 { color: #ccd6f6 !important; }
    .stSelectbox label { color: #8892b0 !important; }
    div[data-testid="stSidebarNav"] { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252836);
        border: 1px solid #2d3147;
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
    }
    .bullish { color: #00ff88 !important; }
    .bearish { color: #ff4444 !important; }
    .neutral { color: #ffaa00 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────
STOCKS = ["NVDA", "MSFT", "GOOGL"]
DB_PATH = "database/stock_data.db"
COLORS = {
    "NVDA": "#76b900",
    "MSFT": "#00a4ef",
    "GOOGL": "#ea4335"
}

# ─────────────────────────────────────────
# DATA LOADERS
# ─────────────────────────────────────────
@st.cache_data
def load_stock_data(symbol):
    df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

@st.cache_data
def load_sentiment(symbol):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM sentiment_data WHERE stock_symbol=? ORDER BY date DESC",
        conn, params=(symbol,)
    )
    conn.close()
    return df

@st.cache_data
def load_prophet_forecast(symbol):
    path = f"models/prophet/{symbol}_prophet.pkl"
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        model = pickle.load(f)
    future = model.make_future_dataframe(periods=30, freq="B")
    forecast = model.predict(future)
    return model, forecast

@st.cache_data
def load_all_data():
    dfs = {}
    for s in STOCKS:
        dfs[s] = load_stock_data(s)
    return dfs

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown("## 📊 Financial Mining")
    st.sidebar.markdown("---")

    page = st.sidebar.radio("Navigate", [
        "🏠 Home Dashboard",
        "📈 Candlestick Mining",
        "💬 Sentiment Mining",
        "🤖 Prediction Dashboard",
        "⚠️ Risk Analytics"
    ])

    st.sidebar.markdown("---")
    symbol = st.sidebar.selectbox("Select Stock", STOCKS)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📅 Date Range")
    dfs = load_all_data()
    df = dfs[symbol]
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    date_range = st.sidebar.date_input(
        "Select Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <small style='color:#8892b0'>
    Real-Time Financial Data Mining<br>
    & Stock Trend Prediction System<br>
    Built with LSTM + Prophet + VADER
    </small>
    """, unsafe_allow_html=True)

    return page, symbol, date_range

# ─────────────────────────────────────────
# PAGE 1 — HOME DASHBOARD
# ─────────────────────────────────────────
def page_home(symbol, date_range):
    st.title("🏠 Financial Data Mining Dashboard")
    st.markdown("Real-Time Stock Analysis | NVDA • MSFT • GOOGL")
    st.markdown("---")

    dfs = load_all_data()

    # KPI Row
    cols = st.columns(len(STOCKS))
    for i, s in enumerate(STOCKS):
        df = dfs[s]
        last = df.iloc[-1]
        prev = df.iloc[-2]
        change = ((last["close"] - prev["close"]) / prev["close"]) * 100
        with cols[i]:
            st.metric(
                label=f"{s} Price",
                value=f"${last['close']:.2f}",
                delta=f"{change:+.2f}%"
            )

    st.markdown("---")

    # Price comparison chart
    st.subheader("📊 Price History Comparison")
    fig = go.Figure()
    for s in STOCKS:
        df = dfs[s]
        if len(date_range) == 2:
            mask = (df["timestamp"].dt.date >= date_range[0]) & \
                   (df["timestamp"].dt.date <= date_range[1])
            df = df[mask]
        # Normalize to 100 for comparison
        norm = df["close"] / df["close"].iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=norm,
            name=s, line=dict(color=COLORS[s], width=2)
        ))
    fig.update_layout(
        template="plotly_dark", height=400,
        yaxis_title="Normalized Price (Base=100)",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Two columns
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Trend Summary")
        for s in STOCKS:
            df = dfs[s]
            last = df.iloc[-1]
            trend = "🟢 Bullish" if last["close"] > last["ema_20"] \
                    else "🔴 Bearish"
            rsi_signal = ""
            if last["rsi"] > 70:
                rsi_signal = "⚠️ Overbought"
            elif last["rsi"] < 30:
                rsi_signal = "💡 Oversold"
            else:
                rsi_signal = "✅ Normal"
            st.markdown(f"""
            <div class='metric-card'>
                <b style='color:#ccd6f6'>{s}</b><br>
                Trend: {trend} &nbsp;|&nbsp;
                RSI: {last['rsi']:.1f} {rsi_signal}<br>
                Close: ${last['close']:.2f} &nbsp;|&nbsp;
                EMA20: ${last['ema_20']:.2f}
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.subheader("🔗 Correlation Matrix")
        prices = pd.DataFrame({s: dfs[s]["close"].values for s in STOCKS})
        corr = prices.corr()
        fig2 = px.imshow(
            corr, text_auto=True,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1
        )
        fig2.update_layout(template="plotly_dark", height=280)
        st.plotly_chart(fig2, use_container_width=True)

    # Volume chart
    st.subheader("📦 Trading Volume")
    fig3 = go.Figure()
    for s in STOCKS:
        df = dfs[s]
        if len(date_range) == 2:
            mask = (df["timestamp"].dt.date >= date_range[0]) & \
                   (df["timestamp"].dt.date <= date_range[1])
            df = df[mask]
        fig3.add_trace(go.Bar(
            x=df["timestamp"], y=df["volume"],
            name=s, marker_color=COLORS[s], opacity=0.7
        ))
    fig3.update_layout(
        template="plotly_dark", height=300,
        barmode="group", hovermode="x unified"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 2 — CANDLESTICK MINING
# ─────────────────────────────────────────
def page_candlestick(symbol, date_range):
    st.title(f"📈 Candlestick Pattern Mining — {symbol}")
    st.markdown("---")

    df = load_stock_data(symbol)

    # Detect patterns
    df["body"] = abs(df["close"] - df["open"])
    df["lower_shadow"] = df[["open","close"]].min(axis=1) - df["low"]
    df["upper_shadow"] = df["high"] - df[["open","close"]].max(axis=1)
    df["doji"] = abs(df["close"]-df["open"]) <= (0.001*df["open"])
    df["hammer"] = (df["lower_shadow"] >= 2*df["body"]) & \
                   (df["upper_shadow"] <= 0.1*df["body"]+0.001) & \
                   (df["body"] > 0)
    df["bullish_engulfing"] = (
        (df["close"] > df["open"]) &
        (df["close"].shift(1) < df["open"].shift(1)) &
        (df["close"] > df["open"].shift(1)) &
        (df["open"] < df["close"].shift(1))
    )
    df["bearish_engulfing"] = (
        (df["close"] < df["open"]) &
        (df["close"].shift(1) > df["open"].shift(1)) &
        (df["close"] < df["open"].shift(1)) &
        (df["open"] > df["close"].shift(1))
    )
    df["morning_star"] = (
        (df["close"].shift(2) < df["open"].shift(2)) &
        (abs(df["close"].shift(1)-df["open"].shift(1)) < df["body"].shift(2)*0.3) &
        (df["close"] > df["open"]) &
        (df["close"] > (df["open"].shift(2)+df["close"].shift(2))/2)
    )

    # Controls
    col1, col2 = st.columns([3, 1])
    with col2:
        days = st.selectbox("Show last N days", [30, 60, 90, 180], index=1)
        show_bb = st.checkbox("Bollinger Bands", value=True)
        show_ema = st.checkbox("EMA Lines", value=True)

    last_n = df.tail(days).copy()

    # Main candlestick chart
    fig = make_subplots(rows=3, cols=1,
                        shared_xaxes=True,
                        row_heights=[0.6, 0.2, 0.2],
                        subplot_titles=[
                            f"{symbol} Candlestick + Patterns",
                            "Volume", "RSI"
                        ])

    fig.add_trace(go.Candlestick(
        x=last_n["timestamp"],
        open=last_n["open"], high=last_n["high"],
        low=last_n["low"], close=last_n["close"],
        name="Price",
        increasing_line_color="#00ff88",
        decreasing_line_color="#ff4444"
    ), row=1, col=1)

    if show_bb:
        fig.add_trace(go.Scatter(
            x=last_n["timestamp"], y=last_n["bb_upper"],
            name="BB Upper",
            line=dict(color="#aaaaaa", width=1, dash="dash")
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=last_n["timestamp"], y=last_n["bb_lower"],
            name="BB Lower",
            line=dict(color="#aaaaaa", width=1, dash="dash"),
            fill="tonexty", fillcolor="rgba(150,150,150,0.1)"
        ), row=1, col=1)

    if show_ema:
        fig.add_trace(go.Scatter(
            x=last_n["timestamp"], y=last_n["ema_20"],
            name="EMA 20",
            line=dict(color="#ff7f0e", width=1)
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=last_n["timestamp"], y=last_n["ema_50"],
            name="EMA 50",
            line=dict(color="#ff0066", width=1)
        ), row=1, col=1)

    # Pattern markers
    patterns_config = {
        "doji": ("purple", "circle", "Doji"),
        "hammer": ("lime", "triangle-up", "Hammer"),
        "bullish_engulfing": ("cyan", "star", "Bullish Engulfing"),
        "bearish_engulfing": ("red", "star", "Bearish Engulfing"),
        "morning_star": ("gold", "diamond", "Morning Star"),
    }
    for pattern, (color, marker, label) in patterns_config.items():
        hits = last_n[last_n[pattern] == True]
        if not hits.empty:
            fig.add_trace(go.Scatter(
                x=hits["timestamp"],
                y=hits["high"] * 1.02,
                mode="markers",
                name=label,
                marker=dict(color=color, size=12, symbol=marker)
            ), row=1, col=1)

    # Volume
    vol_colors = ["#00ff88" if c >= o else "#ff4444"
                  for c, o in zip(last_n["close"], last_n["open"])]
    fig.add_trace(go.Bar(
        x=last_n["timestamp"], y=last_n["volume"],
        name="Volume", marker_color=vol_colors
    ), row=2, col=1)

    # RSI
    fig.add_trace(go.Scatter(
        x=last_n["timestamp"], y=last_n["rsi"],
        name="RSI", line=dict(color="#ff7f0e", width=1.5)
    ), row=3, col=1)
    fig.add_hrect(y0=70, y1=100,
                  fillcolor="rgba(255,0,0,0.1)",
                  line_width=0, row=3, col=1)
    fig.add_hrect(y0=0, y1=30,
                  fillcolor="rgba(0,255,0,0.1)",
                  line_width=0, row=3, col=1)

    fig.update_layout(
        template="plotly_dark", height=700,
        xaxis_rangeslider_visible=False,
        showlegend=True
    )
    st.plotly_chart(fig, use_container_width=True)

    # Pattern summary
    st.subheader("🔍 Pattern Summary")
    cols = st.columns(5)
    patterns = ["doji", "hammer", "bullish_engulfing",
                "bearish_engulfing", "morning_star"]
    labels = ["Doji", "Hammer", "Bull Engulf",
              "Bear Engulf", "Morning Star"]
    for i, (p, l) in enumerate(zip(patterns, labels)):
        with cols[i]:
            count = df[p].sum()
            recent = last_n[p].sum()
            st.metric(l, int(count), f"{int(recent)} recent")

# ─────────────────────────────────────────
# PAGE 3 — SENTIMENT MINING
# ─────────────────────────────────────────
def page_sentiment(symbol):
    st.title(f"💬 Sentiment Mining — {symbol}")
    st.markdown("---")

    sentiment_df = load_sentiment(symbol)

    if sentiment_df.empty:
        st.warning("No sentiment data found. Run sentiment_mining.py first.")
        return

    # KPIs
    avg_score = sentiment_df["sentiment_score"].mean()
    pos = len(sentiment_df[sentiment_df["sentiment_score"] > 0.05])
    neg = len(sentiment_df[sentiment_df["sentiment_score"] < -0.05])
    neu = len(sentiment_df) - pos - neg

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        sentiment_label = "BULLISH 🟢" if avg_score > 0.05 \
                         else ("BEARISH 🔴" if avg_score < -0.05 else "NEUTRAL 🟡")
        st.metric("Overall Sentiment", sentiment_label)
    with col2:
        st.metric("Avg Score", f"{avg_score:.3f}")
    with col3:
        st.metric("Positive Articles", pos)
    with col4:
        st.metric("Negative Articles", neg)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Sentiment distribution
        st.subheader("📊 Score Distribution")
        fig1 = go.Figure(go.Histogram(
            x=sentiment_df["sentiment_score"],
            nbinsx=20,
            marker_color="#00bfff",
            opacity=0.8
        ))
        fig1.update_layout(
            template="plotly_dark", height=300,
            xaxis_title="Sentiment Score",
            yaxis_title="Count"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        # Pie chart
        st.subheader("🥧 Sentiment Breakdown")
        labels = ["Positive", "Negative", "Neutral"]
        values = [pos, neg, neu]
        fig2 = go.Figure(go.Pie(
            labels=labels, values=values,
            marker_colors=["#00ff88", "#ff4444", "#aaaaaa"],
            hole=0.4
        ))
        fig2.update_layout(template="plotly_dark", height=300)
        st.plotly_chart(fig2, use_container_width=True)

    # Sentiment timeline
    st.subheader("📅 Sentiment Over Time")
    sentiment_df["date"] = pd.to_datetime(sentiment_df["date"])
    daily = sentiment_df.groupby("date")["sentiment_score"].mean().reset_index()

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=daily["date"], y=daily["sentiment_score"],
        mode="markers+lines",
        line=dict(color="#ff7f0e", width=1.5),
        marker=dict(
            color=daily["sentiment_score"],
            colorscale="RdYlGn", size=8,
            cmin=-1, cmax=1
        ),
        name="Daily Sentiment"
    ))
    fig3.add_hrect(y0=0.05, y1=1,
                   fillcolor="rgba(0,255,0,0.05)", line_width=0)
    fig3.add_hrect(y0=-1, y1=-0.05,
                   fillcolor="rgba(255,0,0,0.05)", line_width=0)
    fig3.update_layout(template="plotly_dark", height=300)
    st.plotly_chart(fig3, use_container_width=True)

    # Recent headlines
    st.subheader("📰 Recent Headlines")
    recent = sentiment_df.head(10)[["date", "headline", "sentiment_score"]]
    recent["sentiment"] = recent["sentiment_score"].apply(
        lambda x: "🟢 Positive" if x > 0.05
        else ("🔴 Negative" if x < -0.05 else "🟡 Neutral")
    )
    st.dataframe(
        recent[["date", "headline", "sentiment", "sentiment_score"]],
        use_container_width=True
    )

# ─────────────────────────────────────────
# PAGE 4 — PREDICTION DASHBOARD
# ─────────────────────────────────────────
def page_prediction(symbol):
    st.title(f"🤖 Prediction Dashboard — {symbol}")
    st.markdown("---")

    df = load_stock_data(symbol)

    # Prophet forecast
    st.subheader("🔮 Prophet 30-Day Forecast")
    model, forecast = load_prophet_forecast(symbol)

    if forecast is not None:
        last_actual = df["close"].iloc[-1]
        last_forecast = forecast["yhat"].iloc[-1]
        change = ((last_forecast - last_actual) / last_actual) * 100
        upper = forecast["yhat_upper"].iloc[-1]
        lower = forecast["yhat_lower"].iloc[-1]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Current Price", f"${last_actual:.2f}")
        with col2:
            st.metric("30d Forecast", f"${last_forecast:.2f}",
                     f"{change:+.2f}%")
        with col3:
            st.metric("Upper Bound", f"${upper:.2f}")
        with col4:
            st.metric("Lower Bound", f"${lower:.2f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["timestamp"], y=df["close"],
            name="Actual", line=dict(color="#00bfff", width=2)
        ))
        fig.add_trace(go.Scatter(
            x=forecast["ds"], y=forecast["yhat"],
            name="Forecast",
            line=dict(color="#ff7f0e", width=2, dash="dash")
        ))
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast["ds"],
                         forecast["ds"][::-1]]),
            y=pd.concat([forecast["yhat_upper"],
                         forecast["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(255,127,14,0.15)",
            line=dict(color="rgba(255,127,14,0)"),
            name="Confidence Interval"
        ))
        fig.update_layout(
            template="plotly_dark", height=450,
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Prophet model not found. Run prophet_risk.py first.")

    # LSTM results
    st.subheader("🧠 LSTM Model Results")
    lstm_chart = f"models/lstm/{symbol}_results.html"
    if os.path.exists(lstm_chart):
        with open(lstm_chart, "r") as f:
            html = f.read()
        st.components.v1.html(html, height=720, scrolling=True)
    else:
        st.warning("LSTM results not found. Run lstm_model.py first.")

    # All forecasts comparison
    st.subheader("📊 Prophet Forecast Comparison")
    forecast_data = []
    for s in STOCKS:
        _, fc = load_prophet_forecast(s)
        if fc is not None:
            df_s = load_stock_data(s)
            current = df_s["close"].iloc[-1]
            predicted = fc["yhat"].iloc[-1]
            change = ((predicted - current) / current) * 100
            forecast_data.append({
                "Stock": s,
                "Current": current,
                "Forecast": predicted,
                "Change%": change
            })

    if forecast_data:
        fc_df = pd.DataFrame(forecast_data)
        colors = ["#00ff88" if c > 0 else "#ff4444"
                  for c in fc_df["Change%"]]
        fig2 = go.Figure(go.Bar(
            x=fc_df["Stock"], y=fc_df["Change%"],
            marker_color=colors,
            text=fc_df["Change%"].apply(lambda x: f"{x:+.1f}%"),
            textposition="outside"
        ))
        fig2.update_layout(
            template="plotly_dark", height=350,
            title="30-Day Expected Return (%)",
            yaxis_title="Expected Change %"
        )
        st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 5 — RISK ANALYTICS
# ─────────────────────────────────────────
def page_risk(symbol):
    st.title(f"⚠️ Risk Analytics — {symbol}")
    st.markdown("---")

    df = load_stock_data(symbol)
    returns = df["close"].pct_change().dropna()

    # Calculate metrics
    daily_vol = returns.std()
    annual_vol = daily_vol * np.sqrt(252)
    var_95 = np.percentile(returns, 5)
    var_99 = np.percentile(returns, 1)
    rolling_max = df["close"].cummax()
    drawdown = (df["close"] - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    risk_free = 0.04 / 252
    sharpe = (returns.mean() - risk_free) / returns.std() * np.sqrt(252)
    sortino = (returns.mean() - risk_free) / \
              returns[returns < 0].std() * np.sqrt(252)
    annual_return = returns.mean() * 252
    risk_score = min(100, (annual_vol * 100 * 0.5) +
                     (abs(max_drawdown) * 100 * 0.3) +
                     (abs(var_95) * 100 * 0.2))

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Annual Volatility", f"{annual_vol*100:.1f}%")
    with col2:
        st.metric("Max Drawdown", f"{max_drawdown*100:.1f}%")
    with col3:
        st.metric("Sharpe Ratio", f"{sharpe:.2f}")
    with col4:
        risk_label = "🟢 Low" if risk_score < 30 \
                    else ("🟡 Medium" if risk_score < 60 else "🔴 High")
        st.metric("Risk Score", f"{risk_score:.1f}/100", risk_label)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        # Drawdown chart
        st.subheader("📉 Drawdown Analysis")
        fig1 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             row_heights=[0.6, 0.4])
        fig1.add_trace(go.Scatter(
            x=df["timestamp"], y=df["close"],
            name="Price", line=dict(color="#00bfff", width=1.5)
        ), row=1, col=1)
        fig1.add_trace(go.Scatter(
            x=df["timestamp"], y=drawdown * 100,
            name="Drawdown %",
            fill="tozeroy",
            fillcolor="rgba(255,68,68,0.3)",
            line=dict(color="#ff4444", width=1)
        ), row=2, col=1)
        fig1.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        # Returns distribution
        st.subheader("📊 Returns Distribution")
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=returns * 100, nbinsx=50,
            marker_color="#00bfff", opacity=0.7,
            name="Daily Returns"
        ))
        fig2.add_vline(x=var_95 * 100, line_dash="dash",
                       line_color="orange",
                       annotation_text=f"VaR 95%: {var_95*100:.2f}%")
        fig2.add_vline(x=var_99 * 100, line_dash="dash",
                       line_color="red",
                       annotation_text=f"VaR 99%: {var_99*100:.2f}%")
        fig2.update_layout(template="plotly_dark", height=400,
                           xaxis_title="Daily Return %")
        st.plotly_chart(fig2, use_container_width=True)

    # Rolling volatility
    st.subheader("📈 Rolling Volatility (30-Day)")
    rolling_vol = returns.rolling(30).std() * np.sqrt(252) * 100
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=df["timestamp"][1:], y=rolling_vol,
        name="Rolling Volatility",
        fill="tozeroy",
        fillcolor="rgba(255,127,14,0.2)",
        line=dict(color="#ff7f0e", width=1.5)
    ))
    fig3.update_layout(
        template="plotly_dark", height=300,
        yaxis_title="Annualized Volatility %"
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Risk comparison table
    st.subheader("📋 Risk Comparison — All Stocks")
    risk_rows = []
    for s in STOCKS:
        df_s = load_stock_data(s)
        r = df_s["close"].pct_change().dropna()
        av = r.std() * np.sqrt(252)
        rm = df_s["close"].cummax()
        dd = ((df_s["close"] - rm) / rm).min()
        sh = (r.mean() - 0.04/252) / r.std() * np.sqrt(252)
        ar = r.mean() * 252
        rs = min(100, av*100*0.5 + abs(dd)*100*0.3 + abs(np.percentile(r,5))*100*0.2)
        risk_rows.append({
            "Stock": s,
            "Ann. Volatility": f"{av*100:.1f}%",
            "Max Drawdown": f"{dd*100:.1f}%",
            "Sharpe Ratio": f"{sh:.2f}",
            "Annual Return": f"{ar*100:.1f}%",
            "Risk Score": f"{rs:.1f}/100"
        })
    st.dataframe(pd.DataFrame(risk_rows), use_container_width=True)

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    page, symbol, date_range = render_sidebar()

    if page == "🏠 Home Dashboard":
        page_home(symbol, date_range)
    elif page == "📈 Candlestick Mining":
        page_candlestick(symbol, date_range)
    elif page == "💬 Sentiment Mining":
        page_sentiment(symbol)
    elif page == "🤖 Prediction Dashboard":
        page_prediction(symbol)
    elif page == "⚠️ Risk Analytics":
        page_risk(symbol)

if __name__ == "__main__":
    main()