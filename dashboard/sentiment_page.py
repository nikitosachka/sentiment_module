import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

SIDE_COLORS = {
    "pro-Ukrainian": "#005BBB",
    "pro-Russian":   "#CC0000",
    "Neutral":       "#888888",
    "Unknown":       "#CCCCCC",
}
SENTIMENT_COLORS = {
    "positive": "#2ECC71",
    "neutral":  "#95A5A6",
    "negative": "#E74C3C",
}


# ─────────────────────────────────────────────
# Кешовані ресурси
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Завантаження NLP моделі (1-2 хв)...")
def load_sentiment_pipeline():
    from transformers import pipeline
    return pipeline(
        task="text-classification",
        model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
        tokenizer="cardiffnlp/twitter-xlm-roberta-base-sentiment",
        device=-1,       # CPU (для MacBook)
        top_k=None,      # повертає scores для всіх класів
    )


@st.cache_data(show_spinner="Завантаження та вибірка даних...")
def load_posts(posts_path: str, clusters_path: str, sample_size: int) -> pd.DataFrame:
    """Завантажити вибірку постів та приєднати мітку side."""
    # Читаємо тільки потрібні колонки — економія RAM
    df = pd.read_csv(
        posts_path,
        usecols=["id", "peer_id", "date", "message"],
        dtype={"peer_id": str},
        nrows=50_000,
    )

    # Випадкова вибірка
    df = df[df["message"].notna() & (df["message"].str.strip() != "")]
    df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)

    # Приєднуємо side з leiden_clusters
    clusters = pd.read_csv(clusters_path, usecols=["peer_id", "side"])
    clusters["peer_id"] = clusters["peer_id"].astype(str)
    df = df.merge(clusters, on="peer_id", how="left")
    df["side"] = df["side"].fillna("Unknown")
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)

    return df


@st.cache_data(show_spinner="Аналіз тональності (може зайняти 3-5 хв)...")
def run_sentiment(_pipe, posts_path: str, clusters_path: str, sample_size: int) -> pd.DataFrame:
    """Запустити sentiment analysis на вибірці."""
    df = load_posts(posts_path, clusters_path, sample_size)

    texts = df["message"].str[:128].tolist()  # обрізаємо до 128 символів для швидкості

    results = []
    batch_size = 32
    progress = st.progress(0, text="Обробка текстів...")

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        try:
            raw = _pipe(batch, truncation=True, max_length=128)
            for item_scores in raw:
                score_map = {s["label"].lower(): s["score"] for s in item_scores}
                best = max(item_scores, key=lambda x: x["score"])
                results.append({
                    "sentiment": best["label"].lower(),
                    "score":     round(best["score"], 3),
                    "neg":       round(score_map.get("negative", 0), 3),
                    "neu":       round(score_map.get("neutral",  0), 3),
                    "pos":       round(score_map.get("positive", 0), 3),
                })
        except Exception:
            results.extend([{"sentiment": None, "score": None,
                              "neg": None, "neu": None, "pos": None}] * len(batch))

        progress.progress(min((i + batch_size) / len(texts), 1.0),
                          text=f"Оброблено {min(i+batch_size, len(texts))}/{len(texts)} постів")

    progress.empty()

    results_df = pd.DataFrame(results)
    df["sentiment"]       = results_df["sentiment"].values
    df["sentiment_score"] = results_df["score"].values
    df["sent_neg"]        = results_df["neg"].values
    df["sent_neu"]        = results_df["neu"].values
    df["sent_pos"]        = results_df["pos"].values

    return df[df["sentiment"].notna()].reset_index(drop=True)


# ─────────────────────────────────────────────
# Demo-дані
# ─────────────────────────────────────────────
def generate_demo_sentiment(n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    sides = ["pro-Ukrainian", "pro-Russian", "Neutral"]
    sentiments = ["positive", "neutral", "negative"]
    sent_probs = {
        "pro-Ukrainian": [0.45, 0.25, 0.30],
        "pro-Russian":   [0.25, 0.25, 0.50],
        "Neutral":       [0.20, 0.55, 0.25],
    }
    side_col = rng.choice(sides, n, p=[0.42, 0.38, 0.20])
    sent_col = np.array([rng.choice(sentiments, p=sent_probs[s]) for s in side_col])
    dates = pd.date_range("2022-02-24", "2024-02-01", periods=n, tz="UTC")

    return pd.DataFrame({
        "date":      sorted(dates),
        "peer_id":   rng.choice([f"ch_{i}" for i in range(80)], n),
        "side":      side_col,
        "sentiment": sent_col,
        "sent_neg":  rng.uniform(0, 1, n).round(3),
        "sent_neu":  rng.uniform(0, 1, n).round(3),
        "sent_pos":  rng.uniform(0, 1, n).round(3),
        "sentiment_score": rng.uniform(0.6, 0.99, n).round(3),
        "message":   [f"Текст посту {i}" for i in range(n)],
    })


# ─────────────────────────────────────────────
# ГОЛОВНА ФУНКЦІЯ СТОРІНКИ
# ─────────────────────────────────────────────
def show_sentiment_page():
    st.title("💬 Аналіз політичних настроїв")
    st.caption(
        "Sentiment analysis постів Telegram-каналів. "
        "Модель: cardiffnlp/twitter-xlm-roberta-base-sentiment"
    )

    # Sidebar
    with st.sidebar:
        st.subheader("Параметри")
        posts_path    = st.text_input("post_texts_part_1.csv",
                                       value="data/raw/post_texts_part_1.csv")
        clusters_path = st.text_input("leiden_clusters.csv",
                                       value="data/raw/leiden_clusters.csv")
        sample_size   = st.slider("Розмір вибірки", 100, 5000, 500, step=100,
                                   help="Рекомендовано 500 для MacBook 8GB")
        run_btn = st.button("▶ Запустити аналіз", type="primary",
                             use_container_width=True)
        st.caption("⚠️ Перший запуск завантажує модель (~1 GB)")

    # Завантаження даних
    import os
    USE_DEMO = not (os.path.exists(posts_path) and os.path.exists(clusters_path))

    if USE_DEMO:
        st.info("📌 Demo-режим: файли не знайдено. Синтетичні дані.", icon="ℹ️")
        df = generate_demo_sentiment()
    elif run_btn:
        pipe = load_sentiment_pipeline()
        df = run_sentiment(pipe, posts_path, clusters_path, sample_size)
        st.session_state["sent_df"] = df
        st.success(f"✅ Проаналізовано {len(df):,} постів")
    elif "sent_df" in st.session_state:
        df = st.session_state["sent_df"]
    else:
        st.info("👈 Натисніть **Запустити аналіз**")
        st.stop()

    # ── KPI ──────────────────────────────────
    st.subheader("Загальна статистика")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📨 Постів",    f"{len(df):,}")
    k2.metric("😊 Позитивних", f"{(df['sentiment']=='positive').sum():,}")
    k3.metric("😐 Нейтральних",f"{(df['sentiment']=='neutral').sum():,}")
    k4.metric("😠 Негативних", f"{(df['sentiment']=='negative').sum():,}")
    st.divider()

    # ── РОЗПОДІЛ ПО СТОРОНАХ ─────────────────
    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("Тональність по сторонах конфлікту")
        pivot = (
            df.groupby(["side", "sentiment"])
            .size().reset_index(name="count")
        )
        pivot["pct"] = pivot.groupby("side")["count"].transform(
            lambda x: (x / x.sum() * 100).round(1)
        )
        fig = px.bar(
            pivot, x="side", y="pct", color="sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text="pct", barmode="stack", height=380,
            labels={"side": "Сторона", "pct": "%", "sentiment": "Тональність"},
            category_orders={"side": ["pro-Ukrainian", "Neutral", "pro-Russian", "Unknown"]},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="inside")
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Загальний розподіл")
        counts = df["sentiment"].value_counts().reset_index()
        counts.columns = ["sentiment", "count"]
        fig2 = px.pie(
            counts, names="sentiment", values="count",
            color="sentiment", color_discrete_map=SENTIMENT_COLORS,
            hole=0.55, height=380,
        )
        fig2.update_traces(textinfo="percent+label")
        fig2.update_layout(showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── ДИНАМІКА У ЧАСІ ──────────────────────
    st.subheader("Динаміка негативних настроїв у часі")

    selected = st.multiselect(
        "Сторони", ["pro-Ukrainian", "pro-Russian", "Neutral"],
        default=["pro-Ukrainian", "pro-Russian"]
    )

    df_time = df[df["side"].isin(selected)].copy()
    df_time["month"] = df_time["date"].dt.to_period("M").astype(str)

    time_data = (
        df_time.groupby(["month", "side", "sentiment"])
        .size().reset_index(name="count")
    )
    time_data["pct"] = time_data.groupby(["month", "side"])["count"].transform(
        lambda x: (x / x.sum() * 100).round(1)
    )
    neg_data = time_data[time_data["sentiment"] == "negative"]

    fig3 = px.line(
        neg_data, x="month", y="pct", color="side",
        color_discrete_map=SIDE_COLORS, markers=True, height=350,
        labels={"month": "Місяць", "pct": "% негативних", "side": "Сторона"},
    )
    fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)",
                       hovermode="x unified", margin=dict(t=20, b=20))
    fig3.update_xaxes(tickangle=45)
    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # ── ЗРАЗКИ ПОСТІВ ────────────────────────
    st.subheader("🔍 Зразки постів")

    if "sent_df" not in st.session_state:
        st.session_state["sent_df"] = df
    else:
        df = st.session_state["sent_df"]

    col_a, col_b = st.columns(2)
    with col_a:
        sent_filter = st.selectbox(
            "Тональність",
            ["negative", "positive", "neutral"],
            key="sent_filter"
        )
    with col_b:
        side_filter = st.selectbox(
            "Сторона",
            ["Всі"] + sorted(df["side"].dropna().unique().tolist()),
            key="side_filter"
        )

    sample_df = df[df["sentiment"] == sent_filter]
    if side_filter != "Всі":
        sample_df = sample_df[sample_df["side"] == side_filter]

    st.caption(f"Знайдено: {len(sample_df):,} постів")

    for _, row in sample_df.head(5).iterrows():
        with st.expander(f"[{row['side']}] score: {row['sentiment_score']}"):
            st.write(row["message"])


if __name__ == "__main__":
    st.set_page_config(
        page_title="Аналіз настроїв",
        page_icon="💬",
        layout="wide",
    )
    show_sentiment_page()