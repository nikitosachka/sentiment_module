import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SIDE_COLORS = {
    "pro-Ukrainian": "#005BBB",
    "pro-Russian":   "#CC0000",
    "Neutral":       "#888888",
    "neutral":       "#888888",
    "Unknown":       "#CCCCCC",
}

SAMPLE_OPTIONS = {
    "10 000 (швидко)": 10_000,
    "5 000": 5_000,
    "25 000": 25_000,
    "Усі (66 260, ~30с)": None,
}

FEATURE_MODE_OPTIONS = {
    "1. Зважені ознаки (Weighted Meta)": "weighted",
    "2. Семантика + UMAP": "semantic_umap",
    "3. Повний (+ поведінка постів)": "full_posts",
    "0. Базовий (6 ознак, рівні ваги)": "baseline",
}

SEMANTIC_BACKEND_OPTIONS = {
    "TF-IDF + UMAP (швидко)": "tfidf_umap",
    "Multilingual Transformer + UMAP (кешовано)": "transformer_umap",
}


@st.cache_data(show_spinner="HDBSCAN кластеризація channels.csv...", ttl=3600)
def run_clustering(
    channels_path: str,
    validation_path: Optional[str],
    sample_size: Optional[int],
    min_cluster_size: int,
    min_samples: int,
    cluster_selection_method: str,
    feature_mode: str,
    participants_weight: float,
    semantic_backend: str,
    posts_path: Optional[str],
) -> tuple:
    from core.channel_clusterizer import ChannelClusterizer

    clusterizer = ChannelClusterizer(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=cluster_selection_method,
        sample_size=sample_size,
        feature_mode=feature_mode,
        participants_weight=participants_weight,
        semantic_backend=semantic_backend,
    )
    val_arg = validation_path if validation_path and os.path.exists(validation_path) else None
    df = clusterizer.fit_predict(
        channels_path,
        validation_path=val_arg,
        posts_path=posts_path,
    )
    profiles = clusterizer.get_cluster_profiles()
    metrics = clusterizer.metrics_
    val_report = clusterizer.get_validation_report()
    return df, profiles, metrics, val_report


def show_segmentation_page():
    st.title("🔬 Сегментація каналів")
    st.caption(
        "Багаторівнева HDBSCAN-кластеризація Telegram-каналів (`channels.csv`): "
        "зважені метадані, семантика + UMAP та поведінкові ознаки постів."
    )

    # Sidebar
    with st.sidebar:
        st.subheader("Джерела та параметри HDBSCAN")
        channels_path = st.text_input(
            "Файл каналів (channels.csv)",
            value="data/raw/channels.csv",
        )
        validation_path = st.text_input(
            "Еталон для валідації (опціонально)",
            value="data/raw/leiden_clusters.csv",
            help="Використовується лише для зовнішньої оцінки (ARI/NMI/Purity), не бере участі у кластеризації",
        )
        sample_label = st.selectbox(
            "Обсяг вибірки",
            list(SAMPLE_OPTIONS.keys()),
            index=0,
        )
        sample_size = SAMPLE_OPTIONS[sample_label]

        mode_label = st.selectbox(
            "Режим ознак",
            list(FEATURE_MODE_OPTIONS.keys()),
            index=0,
        )
        feature_mode = FEATURE_MODE_OPTIONS[mode_label]

        participants_weight = 0.25
        if feature_mode != "baseline":
            participants_weight = st.slider(
                "Вага масштабу аудиторії (log_participants)",
                0.10, 1.00, 0.25, step=0.05,
            )

        semantic_backend = "tfidf_umap"
        if feature_mode in ("semantic_umap", "full_posts"):
            sem_label = st.selectbox(
                "Семантичний бекенд",
                list(SEMANTIC_BACKEND_OPTIONS.keys()),
                index=0,
            )
            semantic_backend = SEMANTIC_BACKEND_OPTIONS[sem_label]

        posts_path = "data/raw/post_texts_part_1.csv"
        if feature_mode == "full_posts":
            posts_path = st.text_input(
                "Файл постів (для поведінкових ознак)",
                value="data/raw/post_texts_part_1.csv",
            )
            if os.path.exists(posts_path) or os.path.exists("data/processed/channel_post_features.csv"):
                st.caption("✅ Поведінкові дані постів знайдено")
            else:
                st.caption("⚠️ Файл постів не знайдено — буде використано режим `semantic_umap`")

        min_cluster_size = st.slider(
            "Мін. розмір кластера (min_cluster_size)", 30, 500, 150, step=10
        )
        min_samples = st.slider(
            "Мін. сусідів (min_samples)", 5, 50, 15, step=5
        )
        cluster_selection_method = st.selectbox(
            "Метод вибору кластерів", ["eom", "leaf"], index=0
        )
        run_btn = st.button(
            "🔄 Запустити кластеризацію", type="primary", use_container_width=True
        )

    if not os.path.exists(channels_path):
        st.warning(f"Файл не знайдено: {channels_path}")
        st.stop()

    if run_btn:
        df, profiles, metrics, val_report = run_clustering(
            channels_path,
            validation_path,
            sample_size,
            min_cluster_size,
            min_samples,
            cluster_selection_method,
            feature_mode,
            participants_weight,
            semantic_backend,
            posts_path,
        )
        st.session_state["seg_df"] = df
        st.session_state["seg_profiles"] = profiles
        st.session_state["seg_metrics"] = metrics
        st.session_state["seg_val_report"] = val_report
        st.success(f"✅ Сегментовано {len(df):,} каналів (режим: `{feature_mode}`)")

    if "seg_df" not in st.session_state:
        st.info("👈 Налаштуйте параметри і натисніть **Запустити кластеризацію**")
        st.stop()

    df = st.session_state["seg_df"]
    profiles = st.session_state["seg_profiles"]
    metrics = st.session_state.get("seg_metrics", {})
    val_report = st.session_state.get("seg_val_report", pd.DataFrame())

    # ── KPI ──────────────────────────────────
    st.subheader("Загальна статистика")
    n_clusters = int(df.loc[df["cluster_own"] != -1, "cluster_own"].nunique())
    n_noise = int((df["cluster_own"] == -1).sum())
    noise_pct = (n_noise / len(df) * 100) if len(df) else 0.0
    sil = metrics.get("Silhouette")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("📡 Каналів",           f"{len(df):,}")
    k2.metric("🔢 Кластерів HDBSCAN", f"{n_clusters}")
    k3.metric("⚠️ Аномалії / Шум",    f"{n_noise:,} ({noise_pct:.1f}%)")
    k4.metric("📏 Silhouette (без шуму)", f"{sil}" if sil is not None else "—")

    if metrics.get("n_matched", 0) > 0:
        st.caption(
            f"Зовнішня валідація на перетині з Leiden (режим `{metrics.get('feature_mode', '—')}`, "
            f"ознаки постів: {'так' if metrics.get('posts_used') else 'ні'})"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🔗 Збіг із Leiden", f"{metrics['n_matched']:,}")
        m2.metric("🎯 Purity (чистота)", f"{metrics.get('Purity', '—')}")
        m3.metric("📐 ARI (кластери)", f"{metrics.get('ARI', '—')}")
        m4.metric("📐 NMI (кластери)", f"{metrics.get('NMI', '—')}")

    st.divider()

    # ── ГРАФІКИ РОЗПОДІЛУ ────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Розподіл по кластерах HDBSCAN")
        cluster_counts = df["cluster_name"].value_counts().reset_index()
        cluster_counts.columns = ["cluster", "count"]
        fig1 = px.bar(
            cluster_counts,
            x="count",
            y="cluster",
            orientation="h",
            height=360,
            color="cluster",
            labels={"cluster": "Кластер", "count": "Каналів"},
        )
        fig1.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis={"categoryorder": "total ascending"},
            showlegend=False,
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        if not val_report.empty:
            st.subheader("Зіставлення з мітками Leiden")
            fig2 = px.bar(
                val_report,
                x="count",
                y="cluster_name",
                color="leiden_side",
                color_discrete_map=SIDE_COLORS,
                orientation="h",
                barmode="stack",
                height=360,
                labels={
                    "cluster_name": "Кластер HDBSCAN",
                    "count": "Каналів на перетині",
                    "leiden_side": "Сторона (Leiden)",
                },
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis={"categoryorder": "total ascending"},
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig2, use_container_width=True)
        elif "median_participants" in profiles.columns:
            st.subheader("Медіана підписників по кластерах")
            fig2 = px.bar(
                profiles,
                x="median_participants",
                y="cluster_name",
                orientation="h",
                height=360,
                color="cluster_name",
                labels={
                    "cluster_name": "Кластер",
                    "median_participants": "Медіана підписників",
                },
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                yaxis={"categoryorder": "total ascending"},
                showlegend=False,
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── КАРТА 2D (UMAP / PCA) ────────────────
    has_umap = "umap_x" in df.columns and "umap_y" in df.columns
    if has_umap:
        proj_choice = st.radio(
            "Проєкція карти каналів",
            ["UMAP 2D", "PCA 2D"],
            horizontal=True,
        )
    else:
        proj_choice = "PCA 2D"

    x_coord = "umap_x" if proj_choice == "UMAP 2D" and has_umap else "pca_x"
    y_coord = "umap_y" if proj_choice == "UMAP 2D" and has_umap else "pca_y"
    st.subheader(f"🗺️ Карта каналів ({proj_choice})")

    if len(df) > 10_000:
        plot_df = df.sample(n=10_000, random_state=42)
        st.caption("Показано випадкову вибірку 10 000 точок для плавної візуалізації. Колір = кластер HDBSCAN")
    else:
        plot_df = df
        st.caption("Кожна точка — один канал із channels.csv. Колір = кластер HDBSCAN")

    hover_cols = [
        c for c in ["title", "username", "participants_count", "cluster_prob", "leiden_side"]
        if c in plot_df.columns
    ]
    fig_scatter = px.scatter(
        plot_df,
        x=x_coord,
        y=y_coord,
        color="cluster_name",
        hover_data=hover_cols or None,
        labels={x_coord: f"{proj_choice.split()[0]} 1", y_coord: f"{proj_choice.split()[0]} 2", "cluster_name": "Кластер"},
        height=460,
        opacity=0.72,
    )
    fig_scatter.update_traces(marker=dict(size=6))
    fig_scatter.update_layout(plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=20, b=20))
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # ── ПРОФІЛІ КЛАСТЕРІВ (RADAR) ─────────────
    st.subheader("🧬 Профілі кластерів")
    st.caption("Середні значення ознак по кластерах — чим відрізняються виявлені сегменти")

    feature_cols = [
        c for c in [
            "cyrillic_ratio", "uk_ratio", "ru_ratio",
            "log_participants", "log_about_len", "channel_age_years",
            "v_ukraine_ratio", "war_vs_svo_ratio", "post_toxic_rate",
        ]
        if c in profiles.columns
    ]

    if feature_cols:
        fig_radar = go.Figure()
        colors = [
            "#005BBB", "#CC0000", "#2ECC71", "#F39C12",
            "#9B59B6", "#1ABC9C", "#E67E22", "#34495E", "#7F8C8D", "#16A085",
        ]

        for i, row in profiles.iterrows():
            name = row.get("cluster_name", f"Кластер {row['cluster_own']}")
            values = [float(row[f]) for f in feature_cols]
            values_norm = [
                v / max(float(profiles[f].max()), 0.001)
                for v, f in zip(values, feature_cols)
            ]
            values_norm.append(values_norm[0])

            fig_radar.add_trace(go.Scatterpolar(
                r=values_norm,
                theta=feature_cols + [feature_cols[0]],
                fill="toself",
                name=name,
                line_color=colors[i % len(colors)],
                opacity=0.55,
            ))

        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            height=420,
            margin=dict(t=40, b=20),
            legend_title="Кластер",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.divider()

    # ── ТАБЛИЦЯ ──────────────────────────────
    st.subheader("Дані каналів")

    col_a, col_b = st.columns(2)
    with col_a:
        cluster_filter = st.selectbox(
            "Фільтр по кластеру",
            ["Всі"] + sorted(df["cluster_name"].dropna().unique().tolist()),
        )
    with col_b:
        search_query = st.text_input("Пошук за назвою або username", value="")

    only_noise = st.checkbox("Показати тільки аномалії / шум (-1)")

    filtered = df.copy()
    if cluster_filter != "Всі":
        filtered = filtered[filtered["cluster_name"] == cluster_filter]
    if only_noise:
        filtered = filtered[filtered["cluster_own"] == -1]
    if search_query.strip():
        q = search_query.strip().lower()
        t_match = filtered["title"].fillna("").str.lower().str.contains(q, regex=False) if "title" in filtered.columns else False
        u_match = filtered["username"].fillna("").str.lower().str.contains(q, regex=False) if "username" in filtered.columns else False
        filtered = filtered[t_match | u_match]

    max_rows = 500
    if len(filtered) > max_rows:
        st.caption(f"Знайдено: {len(filtered):,} каналів (показано перші {max_rows})")
    else:
        st.caption(f"Показано: {len(filtered):,} каналів")

    display_cols = [
        "id", "title", "username", "participants_count",
        "cluster_name", "cluster_prob", "leiden_side", "date",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]

    st.dataframe(
        filtered[display_cols].head(max_rows).reset_index(drop=True),
        use_container_width=True,
        height=400,
    )


if __name__ == "__main__":
    st.set_page_config(
        page_title="Сегментація каналів",
        page_icon="🔬",
        layout="wide",
    )
    show_segmentation_page()
