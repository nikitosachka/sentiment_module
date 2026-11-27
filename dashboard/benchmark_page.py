import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.theme import (
    ALGO_COLORS,
    CLUSTER_SEQUENCE,
    PLOTLY_CONFIG,
    inject_theme,
    render_empty_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    style_plotly,
)

BENCHMARK_SAMPLES = {
    "10 000 (рекомендовано)": 10_000,
    "5 000 (миттєво)": 5_000,
    "25 000": 25_000,
}

FEATURE_MODE_LABELS = {
    "1. Зважені ознаки (Weighted Meta)": "weighted",
    "2. Семантика + UMAP": "semantic_umap",
    "0. Базовий (6 ознак, рівні ваги)": "baseline",
}


@st.cache_data(show_spinner="Виконання бенчмарку HDBSCAN vs K-Means vs DBSCAN...", ttl=3600)
def execute_benchmark(
    channels_path: str,
    validation_path: Optional[str],
    sample_size: int,
    kmeans_k: int,
    dbscan_eps: float,
    hdbscan_min_cluster_size: int,
    min_samples: int,
    feature_mode: str,
) -> tuple:
    from core.cluster_benchmark import ClusteringBenchmark

    val_arg = validation_path if validation_path and os.path.exists(validation_path) else None
    return ClusteringBenchmark().run(
        channels_path=channels_path,
        validation_path=val_arg,
        sample_size=sample_size,
        kmeans_k=kmeans_k,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=min_samples,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size,
        hdbscan_min_samples=min_samples,
        feature_mode=feature_mode,
    )


@st.cache_data(show_spinner="Виконання Ablation Study (порівняння шарів ознак)...", ttl=3600)
def execute_ablation(
    channels_path: str,
    validation_path: Optional[str],
    posts_path: Optional[str],
    sample_size: int,
    hdbscan_min_cluster_size: int,
    min_samples: int,
) -> pd.DataFrame:
    from core.cluster_benchmark import ClusteringBenchmark

    val_arg = validation_path if validation_path and os.path.exists(validation_path) else None
    posts_arg = posts_path if posts_path and os.path.exists(posts_path) else None
    return ClusteringBenchmark().run_ablation(
        channels_path=channels_path,
        validation_path=val_arg,
        posts_path=posts_arg,
        sample_size=sample_size,
        min_cluster_size=hdbscan_min_cluster_size,
        min_samples=min_samples,
    )


def show_benchmark_page():
    render_page_header(
        title="Бенчмарк кластеризації та Ablation Study",
        subtitle="Порівняння HDBSCAN, K-Means і DBSCAN на матриці channels.csv та оцінка еволюції шарів ознак.",
        kicker="SENTINEL • EXPERIMENTAL BENCHMARK",
        icon_name="scale",
        badges=["HDBSCAN vs K-Means vs DBSCAN", "Ablation Study", "CSV Export"],
        visual_name="benchmark_bars",
    )

    with st.sidebar:
        st.subheader("Параметри експерименту")
        channels_path = st.text_input("channels.csv", value="data/raw/channels.csv", key="bm_ch")
        validation_path = st.text_input("leiden_clusters.csv", value="data/raw/leiden_clusters.csv", key="bm_val")
        posts_path = st.text_input("post_texts_part_1.csv (для Ablation)", value="data/raw/post_texts_part_1.csv", key="bm_posts")

        sample_label = st.selectbox("Розмір вибірки", list(BENCHMARK_SAMPLES.keys()), index=0)
        sample_size = BENCHMARK_SAMPLES[sample_label]

        mode_label = st.selectbox("Режим ознак (для Tab 1)", list(FEATURE_MODE_LABELS.keys()), index=0)
        feature_mode = FEATURE_MODE_LABELS[mode_label]

        kmeans_k = st.slider("K-Means: кількість кластерів (k)", 2, 12, 8, step=1)
        dbscan_eps = st.slider("DBSCAN: радіус (eps)", 0.2, 1.5, 0.7, step=0.1)
        hdb_mcs = st.slider("HDBSCAN: min_cluster_size", 50, 400, 150, step=10)
        min_samples = st.slider("Щільнісні: min_samples", 5, 50, 15, step=5)

    if not os.path.exists(channels_path):
        render_empty_state("database", "Файл не знайдено", f"Перевірте шлях: {channels_path}")
        st.stop()

    tab1, tab2 = st.tabs([
        "HDBSCAN vs K-Means vs DBSCAN",
        "Ablation Study (еволюція ознак)",
    ])

    # ── TAB 1: 3-Algorithm Benchmark ──────────────────────────────────
    with tab1:
        if st.button("Запустити бенчмарк алгоритмів", type="primary"):
            results_df, scatter_dfs = execute_benchmark(
                channels_path, validation_path, sample_size,
                kmeans_k, dbscan_eps, hdb_mcs, min_samples, feature_mode,
            )
            st.session_state["bm_results"] = results_df
            st.session_state["bm_scatter"] = scatter_dfs

        if "bm_results" not in st.session_state:
            render_empty_state(
                "scale",
                "Порівняльний експеримент готовий",
                "Натисніть «Запустити бенчмарк алгоритмів» для порівняння HDBSCAN, K-Means та DBSCAN.",
            )
        else:
            results_df = st.session_state["bm_results"]
            scatter_dfs = st.session_state["bm_scatter"]

            kpi_items = []
            if "ARI" in results_df.columns and results_df["ARI"].notna().any():
                best_ari_row = results_df.loc[results_df["ARI"].idxmax()]
                best_nmi_row = results_df.loc[results_df["NMI"].idxmax()]
                kpi_items.append({"label": "Лідер за ARI", "value": str(best_ari_row["Algorithm"]), "sub": f"ARI = {best_ari_row['ARI']}", "accent": "blue", "icon": "radar"})
                kpi_items.append({"label": "Лідер за NMI", "value": str(best_nmi_row["Algorithm"]), "sub": f"NMI = {best_nmi_row['NMI']}", "accent": "indigo", "icon": "chart"})
            if "Silhouette" in results_df.columns and results_df["Silhouette"].notna().any():
                best_sil_row = results_df.loc[results_df["Silhouette"].idxmax()]
                kpi_items.append({"label": "Лідер за Silhouette", "value": str(best_sil_row["Algorithm"]), "sub": f"{best_sil_row['Silhouette']}", "accent": "emerald", "icon": "check"})
            if kpi_items:
                render_kpi_row(kpi_items)

            render_section_header("Таблиця порівняльних метрик", icon_name="table")
            st.dataframe(results_df, width="stretch")
            st.download_button(
                "Експортувати таблицю для магістерської (CSV)",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="clustering_benchmark.csv",
                mime="text/csv",
            )

            metric_cols = [c for c in ["ARI", "NMI", "Purity", "Silhouette"] if c in results_df.columns]
            if metric_cols:
                render_section_header("Візуальне порівняння метрик якості", icon_name="chart")
                melted = results_df.melt(
                    id_vars=["Algorithm"],
                    value_vars=metric_cols,
                    var_name="Метрика",
                    value_name="Значення",
                ).dropna()
                fig_bar = px.bar(
                    melted,
                    x="Метрика",
                    y="Значення",
                    color="Algorithm",
                    barmode="group",
                    text="Значення",
                    color_discrete_map=ALGO_COLORS,
                )
                fig_bar.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_bar, height=400)
                if not melted.empty:
                    fig_bar.update_yaxes(range=[0, max(float(melted["Значення"].max()) * 1.16, 0.1)])
                st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_CONFIG)

            render_section_header("Порівняння розбиття у просторі PCA 2D", icon_name="radar")
            cols = st.columns(len(scatter_dfs))
            for col, (algo_name, s_df) in zip(cols, scatter_dfs.items()):
                with col:
                    st.markdown(f"**{algo_name}**")
                    fig_sc = px.scatter(
                        s_df,
                        x="pca_x",
                        y="pca_y",
                        color="cluster_label",
                        color_discrete_sequence=CLUSTER_SEQUENCE,
                        hover_data=["title"],
                        opacity=0.75,
                        labels={"pca_x": "PCA 1", "pca_y": "PCA 2", "cluster_label": "Кластер"},
                    )
                    fig_sc.update_traces(marker=dict(size=4))
                    style_plotly(fig_sc, height=360, showlegend=False, margin={"t": 14, "b": 14, "l": 10, "r": 10})
                    st.plotly_chart(fig_sc, width="stretch", config=PLOTLY_CONFIG)

    # ── TAB 2: Ablation Study ─────────────────────────────────────────
    with tab2:
        st.caption(
            "Покрокове порівняння режимів HDBSCAN: baseline (6 рівних ознак) → "
            "weighted (відбір + ваги) → semantic_umap (TF-IDF + UMAP) [→ full_posts за наявності постів]."
        )
        if st.button("Запустити Ablation Study", type="primary"):
            ablation_df = execute_ablation(
                channels_path, validation_path, posts_path,
                sample_size, hdb_mcs, min_samples,
            )
            st.session_state["bm_ablation"] = ablation_df

        if "bm_ablation" not in st.session_state:
            render_empty_state(
                "sparkles",
                "Ablation Study готовий до запуску",
                "Натисніть «Запустити Ablation Study», щоб оцінити приріст метрик від кожного шару ознак.",
            )
        else:
            ablation_df = st.session_state["bm_ablation"]
            st.dataframe(ablation_df, width="stretch")
            st.download_button(
                "Експортувати Ablation Study (CSV)",
                data=ablation_df.to_csv(index=False).encode("utf-8"),
                file_name="ablation_study_hdbscan.csv",
                mime="text/csv",
            )

            ab_cols = [c for c in ["Silhouette", "ARI", "NMI", "Purity"] if c in ablation_df.columns]
            if ab_cols:
                melted_ab = ablation_df.melt(
                    id_vars=["Mode"],
                    value_vars=ab_cols,
                    var_name="Метрика",
                    value_name="Значення",
                ).dropna()
                fig_ab = px.bar(
                    melted_ab,
                    x="Mode",
                    y="Значення",
                    color="Метрика",
                    barmode="group",
                    text="Значення",
                    color_discrete_sequence=CLUSTER_SEQUENCE,
                    labels={"Mode": "Режим ознак"},
                )
                fig_ab.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
                style_plotly(fig_ab, height=410)
                if not melted_ab.empty:
                    fig_ab.update_yaxes(range=[0, max(float(melted_ab["Значення"].max()) * 1.16, 0.1)])
                st.plotly_chart(fig_ab, width="stretch", config=PLOTLY_CONFIG)


if __name__ == "__main__":
    st.set_page_config(page_title="Бенчмарк кластеризації", page_icon="⚖️", layout="wide")
    inject_theme()
    show_benchmark_page()
