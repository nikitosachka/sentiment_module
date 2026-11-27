import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import (
    CLUSTER_SEQUENCE,
    PLOTLY_CONFIG,
    SIDE_COLORS,
    inject_theme,
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    style_plotly,
)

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

RADAR_LABELS = {
    "cyrillic_ratio": "Кирилиця",
    "uk_ratio": "Укр. мова",
    "ru_ratio": "Рос. мова",
    "log_participants": "Аудиторія",
    "log_about_len": "Опис",
    "channel_age_years": "Вік",
    "v_ukraine_ratio": "«в Україні»",
    "war_vs_svo_ratio": "Війна/СВО",
    "post_toxic_rate": "Токсичність",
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
    render_page_header(
        title="Сегментація Telegram-каналів (HDBSCAN + UMAP)",
        subtitle="Щільнісна кластеризація нерозміченого корпусу channels.csv із виділенням шумових аномалій (-1).",
        kicker="SENTINEL • CHANNEL SEGMENTATION",
        icon_name="layers",
        badges=["HDBSCAN", "UMAP", "4 режими ознак"],
        visual_name="clusters",
    )

    with st.sidebar:
        st.subheader("Параметри HDBSCAN")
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
                st.caption("Поведінкові дані постів знайдено.")
            else:
                st.caption("Файл постів не знайдено — fallback у semantic_umap.")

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
            "Запустити кластеризацію", type="primary", width="stretch"
        )

    if not os.path.exists(channels_path):
        render_empty_state(
            "database",
            "Файл даних не знайдено",
            f"Перевірте шлях до датасету каналів: {channels_path}",
        )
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
        st.success(f"Сегментовано {len(df):,} каналів (режим: {feature_mode}).")

    if "seg_df" not in st.session_state:
        render_empty_state(
            "layers",
            "Готово до запуску сегментації",
            "Оберіть режим ознак і гіперпараметри HDBSCAN у бічній панелі та натисніть «Запустити кластеризацію».",
        )
        st.stop()

    df = st.session_state["seg_df"]
    profiles = st.session_state["seg_profiles"]
    metrics = st.session_state.get("seg_metrics", {})
    val_report = st.session_state.get("seg_val_report", pd.DataFrame())

    # ── KPI ──────────────────────────────────
    render_section_header("Загальна статистика", f"Режим: {metrics.get('feature_mode', '—')}", icon_name="chart")
    n_clusters = int(df.loc[df["cluster_own"] != -1, "cluster_own"].nunique())
    n_noise = int((df["cluster_own"] == -1).sum())
    noise_pct = (n_noise / len(df) * 100) if len(df) else 0.0
    sil = metrics.get("Silhouette")

    render_kpi_row([
        {"label": "Проаналізовано каналів", "value": f"{len(df):,}", "accent": "blue", "icon": "database"},
        {"label": "Кластерів HDBSCAN", "value": f"{n_clusters}", "sub": "без фіксованого k", "accent": "indigo", "icon": "layers"},
        {"label": "Аномалії / Шум (-1)", "value": f"{n_noise:,}", "sub": f"{noise_pct:.1f}% вибірки", "accent": "orange", "icon": "alert"},
        {"label": "Silhouette (без шуму)", "value": f"{sil}" if sil is not None else "—", "sub": "внутрішня компактність", "accent": "emerald", "icon": "check"},
    ])

    if metrics.get("n_matched", 0) > 0:
        render_section_header(
            "Зовнішня валідація проти еталону Leiden",
            f"ознаки постів: {'так' if metrics.get('posts_used') else 'ні'}",
            icon_name="radar",
        )
        render_kpi_row([
            {"label": "Збіг із Leiden", "value": f"{metrics['n_matched']:,}", "sub": "каналів на перетині", "accent": "cyan", "icon": "database"},
            {"label": "Purity (чистота)", "value": f"{metrics.get('Purity', '—')}", "sub": "точність домінантного табору", "accent": "emerald", "icon": "check"},
            {"label": "ARI (кластери)", "value": f"{metrics.get('ARI', '—')}", "sub": "Adjusted Rand Index", "accent": "blue", "icon": "radar"},
            {"label": "NMI (кластери)", "value": f"{metrics.get('NMI', '—')}", "sub": "Normalized Mutual Info", "accent": "amber", "icon": "chart"},
        ])

    # ── ГРАФІКИ РОЗПОДІЛУ ────────────────────
    render_section_header("Структура та зіставлення кластерів", icon_name="chart")
    col1, col2 = st.columns(2)

    with col1:
        cluster_counts = df["cluster_name"].value_counts().reset_index()
        cluster_counts.columns = ["cluster", "count"]
        fig1 = px.bar(
            cluster_counts,
            x="count",
            y="cluster",
            orientation="h",
            color="cluster",
            color_discrete_sequence=CLUSTER_SEQUENCE,
            title="Розподіл каналів по кластерах HDBSCAN",
            labels={"cluster": "Кластер", "count": "Каналів"},
        )
        fig1.update_layout(yaxis={"categoryorder": "total ascending"})
        style_plotly(fig1, height=380, showlegend=False)
        st.plotly_chart(fig1, width="stretch", config=PLOTLY_CONFIG)

    with col2:
        if not val_report.empty:
            fig2 = px.bar(
                val_report,
                x="count",
                y="cluster_name",
                color="leiden_side",
                color_discrete_map=SIDE_COLORS,
                orientation="h",
                barmode="stack",
                title="Зіставлення з еталонними мітками Leiden",
                labels={
                    "cluster_name": "Кластер HDBSCAN",
                    "count": "Каналів на перетині",
                    "leiden_side": "Сторона (Leiden)",
                },
            )
            fig2.update_layout(yaxis={"categoryorder": "total ascending"})
            style_plotly(fig2, height=380)
            st.plotly_chart(fig2, width="stretch", config=PLOTLY_CONFIG)
        elif "median_participants" in profiles.columns:
            fig2 = px.bar(
                profiles,
                x="median_participants",
                y="cluster_name",
                orientation="h",
                color="cluster_name",
                color_discrete_sequence=CLUSTER_SEQUENCE,
                title="Медіана підписників по кластерах",
                labels={
                    "cluster_name": "Кластер",
                    "median_participants": "Медіана підписників",
                },
            )
            fig2.update_layout(yaxis={"categoryorder": "total ascending"})
            style_plotly(fig2, height=380, showlegend=False)
            st.plotly_chart(fig2, width="stretch", config=PLOTLY_CONFIG)

    # ── КАРТА 2D (UMAP / PCA) ────────────────
    has_umap = "umap_x" in df.columns and "umap_y" in df.columns
    proj_choice = (
        st.radio("Проєкція карти каналів", ["UMAP 2D", "PCA 2D"], horizontal=True)
        if has_umap
        else "PCA 2D"
    )
    x_coord = "umap_x" if proj_choice == "UMAP 2D" and has_umap else "pca_x"
    y_coord = "umap_y" if proj_choice == "UMAP 2D" and has_umap else "pca_y"

    render_section_header(
        f"Карта каналів ({proj_choice})",
        "Наведіть на точку для деталей каналу",
        icon_name="radar",
    )

    if len(df) > 10_000:
        plot_df = df.sample(n=10_000, random_state=42)
        st.caption("Показано випадкову вибірку 10 000 точок для плавної візуалізації.")
    else:
        plot_df = df

    hover_cols = [
        c for c in ["title", "username", "participants_count", "cluster_prob", "leiden_side"]
        if c in plot_df.columns
    ]
    fig_scatter = px.scatter(
        plot_df,
        x=x_coord,
        y=y_coord,
        color="cluster_name",
        color_discrete_sequence=CLUSTER_SEQUENCE,
        hover_data=hover_cols or None,
        labels={x_coord: f"{proj_choice.split()[0]} 1", y_coord: f"{proj_choice.split()[0]} 2", "cluster_name": "Кластер"},
        opacity=0.80,
    )
    fig_scatter.update_traces(marker=dict(size=6, line=dict(width=0.35, color="#09090B")))
    style_plotly(fig_scatter, height=470)
    st.plotly_chart(fig_scatter, width="stretch", config=PLOTLY_CONFIG)

    # ── ПРОФІЛІ КЛАСТЕРІВ (RADAR) ─────────────
    render_section_header("Профілі кластерів", "Порівняння нормованих ознак", icon_name="activity")
    feature_cols = [
        c for c in [
            "cyrillic_ratio", "uk_ratio", "ru_ratio",
            "log_participants", "log_about_len", "channel_age_years",
            "v_ukraine_ratio", "war_vs_svo_ratio", "post_toxic_rate",
        ]
        if c in profiles.columns
    ]

    if feature_cols:
        theta_labels = [RADAR_LABELS.get(f, f) for f in feature_cols]
        fig_radar = go.Figure()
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
                theta=theta_labels + [theta_labels[0]],
                fill="toself",
                name=name,
                line=dict(color=CLUSTER_SEQUENCE[i % len(CLUSTER_SEQUENCE)], width=2),
                opacity=0.58,
            ))

        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(17, 19, 24, 0.55)",
                radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(255, 255, 255, 0.12)"),
                angularaxis=dict(gridcolor="rgba(255, 255, 255, 0.12)"),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
            ),
        )
        style_plotly(fig_radar, height=470, margin={"t": 36, "b": 78, "l": 45, "r": 45})
        st.plotly_chart(fig_radar, width="stretch", config=PLOTLY_CONFIG)

    # ── ТАБЛИЦЯ ──────────────────────────────
    render_section_header("Реєстр сегментованих каналів", icon_name="table")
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
        width="stretch",
        height=400,
    )


if __name__ == "__main__":
    st.set_page_config(
        page_title="Сегментація каналів",
        page_icon="🔬",
        layout="wide",
    )
    inject_theme()
    show_segmentation_page()
