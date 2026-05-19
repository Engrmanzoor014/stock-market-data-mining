import pandas as pd
import numpy as np
import requests
import sqlite3
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime, timedelta
import time
from dotenv import load_dotenv
import os
import time

DB_PATH = "database/stock_data.db"
STOCKS = ["NVDA", "MSFT", "GOOGL"]
COMPANY_NAMES = {
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "GOOGL": "Google"
}

# ─────────────────────────────────────────
# IMPORTANT: GET YOUR FREE API KEY FROM
# https://newsapi.org/register
# PASTE IT BELOW
# ─────────────────────────────────────────
load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "YOUR_API_KEY_HERE")

analyzer = SentimentIntensityAnalyzer()

# ─────────────────────────────────────────
# 1. FETCH NEWS
# ─────────────────────────────────────────
def fetch_news(symbol):
    company = COMPANY_NAMES[symbol]
    print(f"\nFetching news for {company}...")

    if NEWS_API_KEY == "YOUR_API_KEY_HERE":
        print("  No API key found. Using simulated news data.")
        return generate_simulated_news(symbol)

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": f"{company} stock",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 50,
        "apiKey": NEWS_API_KEY
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        if data.get("status") != "ok":
            print(f"  API error: {data.get('message')}. Using simulated data.")
            return generate_simulated_news(symbol)

        articles = data.get("articles", [])
        news_list = []
        for a in articles:
            if a.get("title") and a.get("publishedAt"):
                news_list.append({
                    "headline": a["title"],
                    "date": a["publishedAt"][:10],
                    "stock_symbol": symbol
                })
        print(f"  Fetched {len(news_list)} real articles")
        return news_list

    except Exception as e:
        print(f"  Error: {e}. Using simulated data.")
        return generate_simulated_news(symbol)

# ─────────────────────────────────────────
# 2. SIMULATED NEWS (fallback)
# ─────────────────────────────────────────
def generate_simulated_news(symbol):
    company = COMPANY_NAMES[symbol]
    templates = [
        f"{company} reports record quarterly earnings beating expectations",
        f"{company} stock surges on strong AI revenue growth",
        f"{company} announces major partnership deal boosting shares",
        f"{company} faces regulatory scrutiny over market practices",
        f"{company} stock drops amid broader market selloff",
        f"{company} cuts workforce in major restructuring plan",
        f"{company} launches new product line exceeding analyst forecasts",
        f"{company} CEO confident about future growth prospects",
        f"{company} misses revenue targets causing investor concern",
        f"{company} expands into new markets with strategic acquisition",
        f"Analysts upgrade {company} stock to strong buy rating",
        f"{company} faces competition pressure from emerging rivals",
        f"{company} data center business drives massive revenue increase",
        f"Investors worried about {company} valuation at current levels",
        f"{company} wins major government contract worth billions",
    ]
    news_list = []
    base_date = datetime.now() - timedelta(days=30)
    for i, headline in enumerate(templates):
        date = base_date + timedelta(days=i * 2)
        news_list.append({
            "headline": headline,
            "date": date.strftime("%Y-%m-%d"),
            "stock_symbol": symbol
        })
    print(f"  Generated {len(news_list)} simulated articles")
    return news_list

# ─────────────────────────────────────────
# 3. VADER SENTIMENT ANALYSIS
# ─────────────────────────────────────────
def analyze_sentiment(news_list, symbol):
    print(f"  Analyzing sentiment for {symbol}...")
    results = []
    for item in news_list:
        scores = analyzer.polarity_scores(item["headline"])
        item["sentiment_score"] = scores["compound"]
        item["positive"] = scores["pos"]
        item["negative"] = scores["neg"]
        item["neutral"] = scores["neu"]
        if scores["compound"] >= 0.05:
            item["sentiment_label"] = "Positive"
        elif scores["compound"] <= -0.05:
            item["sentiment_label"] = "Negative"
        else:
            item["sentiment_label"] = "Neutral"
        results.append(item)

    df = pd.DataFrame(results)

    pos = len(df[df["sentiment_label"] == "Positive"])
    neg = len(df[df["sentiment_label"] == "Negative"])
    neu = len(df[df["sentiment_label"] == "Neutral"])
    avg = df["sentiment_score"].mean()

    print(f"  Positive: {pos} | Negative: {neg} | Neutral: {neu}")
    print(f"  Average sentiment score: {avg:.3f}")

    if avg >= 0.05:
        print(f"  Overall sentiment: BULLISH")
    elif avg <= -0.05:
        print(f"  Overall sentiment: BEARISH")
    else:
        print(f"  Overall sentiment: NEUTRAL")

    return df

# ─────────────────────────────────────────
# 4. SAVE TO DATABASE
# ─────────────────────────────────────────
def save_sentiment_to_db(df):
    conn = sqlite3.connect(DB_PATH)
    saved = 0
    for _, row in df.iterrows():
        try:
            conn.execute("""
                INSERT INTO sentiment_data
                (headline, sentiment_score, stock_symbol, date)
                VALUES (?, ?, ?, ?)
            """, (row["headline"], row["sentiment_score"],
                  row["stock_symbol"], row["date"]))
            saved += 1
        except Exception as e:
            pass
    conn.commit()
    conn.close()
    print(f"  Saved {saved} sentiment records to database")

# ─────────────────────────────────────────
# 5. SENTIMENT vs PRICE CORRELATION
# ─────────────────────────────────────────
def sentiment_price_correlation(sentiment_df, symbol):
    price_df = pd.read_csv(f"data/processed/{symbol}_processed.csv")
    price_df["timestamp"] = pd.to_datetime(price_df["timestamp"])
    price_df["date"] = price_df["timestamp"].dt.strftime("%Y-%m-%d")

    daily_sentiment = sentiment_df.groupby("date")["sentiment_score"].mean().reset_index()
    merged = pd.merge(daily_sentiment, price_df[["date", "close"]], on="date", how="inner")

    if len(merged) > 1:
        corr = merged["sentiment_score"].corr(merged["close"])
        print(f"  Sentiment-Price correlation: {corr:.3f}")
    else:
        print(f"  Not enough overlapping dates for correlation")
        corr = 0

    return corr

# ─────────────────────────────────────────
# 6. VISUALIZE SENTIMENT
# ─────────────────────────────────────────
def visualize_sentiment(sentiment_df, symbol):
    # Pie chart needs its own figure
    label_counts = sentiment_df["sentiment_label"].value_counts()

    fig1 = go.Figure(go.Pie(
        labels=label_counts.index,
        values=label_counts.values,
        marker_colors=["#00ff88", "#ff4444", "#aaaaaa"]
    ))
    fig1.update_layout(
        title=f"{symbol} - Sentiment Labels",
        template="plotly_dark", height=400
    )

    # Rest of charts in subplots
    fig2 = make_subplots(rows=2, cols=1,
                         subplot_titles=[
                             "Sentiment Score Distribution",
                             "Sentiment Over Time"
                         ])

    fig2.add_trace(go.Histogram(
        x=sentiment_df["sentiment_score"],
        nbinsx=20,
        name="Score Distribution",
        marker_color="#00bfff"
    ), row=1, col=1)

    fig2.add_trace(go.Scatter(
        x=sentiment_df["date"],
        y=sentiment_df["sentiment_score"],
        mode="markers+lines",
        name="Sentiment Score",
        line=dict(color="#ff7f0e"),
        marker=dict(
            color=sentiment_df["sentiment_score"],
            colorscale="RdYlGn",
            size=8
        )
    ), row=2, col=1)
    fig2.add_hline(y=0.05, line_dash="dash", line_color="green", row=2, col=1)
    fig2.add_hline(y=-0.05, line_dash="dash", line_color="red", row=2, col=1)

    fig2.update_layout(
        template="plotly_dark",
        height=600,
        title=f"{symbol} - Sentiment Mining Dashboard",
        showlegend=False
    )

    os.makedirs("data/sentiment", exist_ok=True)
    path1 = f"data/sentiment/{symbol}_sentiment_pie.html"
    path2 = f"data/sentiment/{symbol}_sentiment.html"
    fig1.write_html(path1)
    fig2.write_html(path2)
    print(f"  Charts saved: {path2} and {path1}")
# ─────────────────────────────────────────
# 7. OVERALL SENTIMENT COMPARISON
# ─────────────────────────────────────────
def compare_sentiments(all_sentiments):
    print("\n--- Sentiment Comparison Across Stocks ---")
    print(f"{'Stock':<8} {'Avg Score':>10} {'Positive':>10} {'Negative':>10} {'Outlook':>10}")
    print("-" * 52)

    summary = []
    for symbol, df in all_sentiments.items():
        avg = df["sentiment_score"].mean()
        pos = len(df[df["sentiment_label"] == "Positive"])
        neg = len(df[df["sentiment_label"] == "Negative"])
        outlook = "BULLISH" if avg >= 0.05 else ("BEARISH" if avg <= -0.05 else "NEUTRAL")
        print(f"{symbol:<8} {avg:>10.3f} {pos:>10} {neg:>10} {outlook:>10}")
        summary.append({"symbol": symbol, "avg_score": avg,
                        "positive": pos, "negative": neg})

    df_summary = pd.DataFrame(summary)
    fig = go.Figure()
    colors = ["#00ff88" if s >= 0.05 else "#ff4444" if s <= -0.05
              else "#aaaaaa" for s in df_summary["avg_score"]]
    fig.add_trace(go.Bar(
        x=df_summary["symbol"],
        y=df_summary["avg_score"],
        marker_color=colors,
        text=df_summary["avg_score"].round(3),
        textposition="outside"
    ))
    fig.update_layout(
        title="Sentiment Comparison — NVDA vs MSFT vs GOOGL",
        template="plotly_dark",
        height=400,
        yaxis_title="Average Sentiment Score"
    )
    fig.write_html("data/sentiment/sentiment_comparison.html")
    print("\nComparison chart saved: data/sentiment/sentiment_comparison.html")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def run():
    print("=== Day 5: Sentiment Mining ===")
    print("NOTE: Get free API key from https://newsapi.org/register")
    print("      Without key, simulated news data will be used.\n")

    all_sentiments = {}
    for symbol in STOCKS:
        news = fetch_news(symbol)
        sentiment_df = analyze_sentiment(news, symbol)
        save_sentiment_to_db(sentiment_df)
        sentiment_price_correlation(sentiment_df, symbol)
        visualize_sentiment(sentiment_df, symbol)
        all_sentiments[symbol] = sentiment_df
        time.sleep(1)

    compare_sentiments(all_sentiments)

    print("\n=== Day 5 Complete! ===")
    print("Open charts:")
    for symbol in STOCKS:
        print(f"  data/sentiment/{symbol}_sentiment.html")
    print("  data/sentiment/sentiment_comparison.html")

if __name__ == "__main__":
    run()