# Запуск: streamlit run dashboard/main.py
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from dashboard.theme import (
    inject_theme,
    render_feature_card,
    render_kpi_row,
    render_kv_table_card,
    render_main_hero,
    render_metric_bars_card,
    render_page_header,
    render_pipeline_flow,
    render_section_header,
    render_sidebar_telemetry,
    render_topbar_header,
)

st.set_page_config(
    page_title="Sentinel — Аналіз інформаційних ризиків",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

# ─────────────────────────────────────────────
# Навігація (верхня панель) + розумний сайдбар
# ─────────────────────────────────────────────
NAV_OPTIONS = [
    "Огляд системи",
    "Сегментація каналів",
    "Аналіз тональності",
    "Моніторинг ризиків",
    "Бенчмарк і Ablation",
    "Документація",
]
PARAM_PAGES = {"Сегментація каналів", "Аналіз тональності", "Бенчмарк і Ablation"}
SIDEBAR_HINTS = {
    "Огляд системи": (
        "Оберіть потрібний аналітичний модуль у верхній панелі навігації або натисніть кнопку на картці нижче."
    ),
    "Моніторинг ризиків": (
        "Параметри скорингу ризику, Z-score сплесків та Live-перевірки тексту розміщені безпосередньо у вкладках сторінки."
    ),
    "Документація": (
        "Довідкові матеріали, параметри корпусу Zenodo 2015–2024 та принципи архітектури SOLID."
    ),
}

st.session_state.setdefault("nav", "Огляд системи")


def _go_to(target: str) -> None:
    st.session_state["nav"] = target


render_topbar_header(
    seg_ready="seg_df" in st.session_state,
    sent_ready="sent_df" in st.session_state,
)
page = st.segmented_control(
    "Навігація",
    options=NAV_OPTIONS,
    selection_mode="single",
    required=True,
    key="nav",
    width="stretch",
    label_visibility="collapsed",
)
if not page:
    page = st.session_state.get("nav", NAV_OPTIONS[0])

if page not in PARAM_PAGES:
    seg_df = st.session_state.get("seg_df")
    sent_df = st.session_state.get("sent_df")
    files_status = [
        ("channels.csv", os.path.exists("data/raw/channels.csv")),
        ("leiden_clusters.csv", os.path.exists("data/raw/leiden_clusters.csv")),
        ("post_texts_part_1.csv", os.path.exists("data/raw/post_texts_part_1.csv")),
    ]
    with st.sidebar:
        render_sidebar_telemetry(
            page_name=page,
            seg_count=len(seg_df) if seg_df is not None else None,
            sent_count=len(sent_df) if sent_df is not None else None,
            risk_ready=("seg_df" in st.session_state) or ("risk_scored_df" in st.session_state),
            files_status=files_status,
            hint=SIDEBAR_HINTS.get(page, ""),
        )

# ─────────────────────────────────────────────
# СТОРІНКА: Огляд системи
# ─────────────────────────────────────────────
if page == "Огляд системи":
    render_main_hero(
        title="Інтелектуальна програмна система моніторингу та аналізу інформаційних ризиків",
        subtitle=(
            "Магістерська платформа для щільнісної сегментації Telegram-каналів (HDBSCAN + UMAP), "
            "мультимовного NLP-аналізу тональності (XLM-RoBERTa), скорингу ризиків і детекції сплесків у часі."
        ),
        badges=["HDBSCAN + UMAP", "XLM-RoBERTa", "66 260 каналів", "79.5M+ постів"],
        kicker="SENTINEL • MASTER'S INTELLIGENCE CONSOLE",
    )

    render_kpi_row([
        {"label": "Корпус каналів", "value": "66 260", "sub": "сирі метадані channels.csv", "accent": "blue", "icon": "database"},
        {"label": "Silhouette (Weighted)", "value": "0.651", "sub": "проти 0.356 у baseline", "accent": "emerald", "icon": "chart"},
        {"label": "Узгодженість ARI", "value": "0.692", "sub": "вдвічі вище за K-Means (0.219)", "accent": "indigo", "icon": "radar"},
        {"label": "Чистота (Purity)", "value": "94.2%", "sub": "на перетині з еталоном Leiden", "accent": "amber", "icon": "check"},
    ])

    render_section_header("Аналітичні модулі", "Робочі простори системи", icon_name="compass")

    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        render_feature_card(
            icon_name="layers",
            title="Сегментація каналів",
            tag="HDBSCAN + UMAP",
            summary="Щільнісна кластеризація сирих каналів без фіксованого k та виділення шумових аномалій.",
            bullets=[
                "4 режими: baseline, weighted, semantic_umap, full_posts",
                "Інтерактивні карти UMAP 2D / PCA 2D та профілі кластерів",
            ],
            accent="blue",
        )
        st.button(
            "Відкрити сегментацію →",
            key="btn_seg",
            type="primary",
            width="stretch",
            on_click=_go_to,
            args=("Сегментація каналів",),
        )

    with row1_c2:
        render_feature_card(
            icon_name="message",
            title="Аналіз тональності",
            tag="XLM-RoBERTa",
            summary="Трансформерна класифікація емоційного забарвлення мультимовних постів Telegram.",
            bullets=[
                "Оцінка Positive / Neutral / Negative без машинного перекладу",
                "Розподіл по сторонах конфлікту та динаміка у часі",
            ],
            accent="indigo",
        )
        st.button(
            "Відкрити тональність →",
            key="btn_sent",
            type="primary",
            width="stretch",
            on_click=_go_to,
            args=("Аналіз тональності",),
        )

    st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        render_feature_card(
            icon_name="alert",
            title="Моніторинг ризиків",
            tag="RiskScorer + Spikes",
            summary="Комплексне виявлення ризикових джерел, часових аномалій та миттєва перевірка тексту.",
            bullets=[
                "Інтегральний Risk Score (0–100) із деталізацією тригерів",
                "Ковзний Z-score детектор сплесків + Live-перевірка",
            ],
            accent="crimson",
        )
        st.button(
            "Відкрити моніторинг →",
            key="btn_risk",
            type="primary",
            width="stretch",
            on_click=_go_to,
            args=("Моніторинг ризиків",),
        )

    with row2_c2:
        render_feature_card(
            icon_name="scale",
            title="Бенчмарк і Ablation",
            tag="HDBSCAN vs K-Means",
            summary="Експериментальне порівняння алгоритмів кластеризації та оцінка внеску інженерії ознак.",
            bullets=[
                "Метрики Silhouette, Davies-Bouldin, ARI, NMI та Purity",
                "Покроковий Ablation Study (4 режими) та експорт у CSV",
            ],
            accent="emerald",
        )
        st.button(
            "Відкрити бенчмарк →",
            key="btn_bench",
            type="primary",
            width="stretch",
            on_click=_go_to,
            args=("Бенчмарк і Ablation",),
        )

    render_section_header("Результати та потік даних", "Experimental Summary", icon_name="bolt")
    mcol1, mcol2 = st.columns([1.05, 1.45])
    with mcol1:
        render_metric_bars_card(
            title="Порівняння якості кластеризації",
            subtitle="10 000 каналів • channels.csv",
            bars=[
                {"label": "Weighted HDBSCAN — Purity", "value": "94.2%", "pct": 94.2, "accent": "emerald"},
                {"label": "Weighted HDBSCAN — ARI", "value": "0.692", "pct": 69.2, "accent": "blue"},
                {"label": "Weighted HDBSCAN — Silhouette", "value": "0.651", "pct": 65.1, "accent": "cyan"},
                {"label": "Baseline HDBSCAN — ARI", "value": "0.450", "pct": 45.0, "accent": "indigo"},
                {"label": "K-Means (k=8) — ARI", "value": "0.219", "pct": 21.9, "accent": "crimson"},
            ],
        )
    with mcol2:
        render_kv_table_card(
            title="Архітектура програмних модулів",
            subtitle="core/ & dashboard/",
            rows=[
                ("DataLoader", "core/data_loader.py", "CSV-стрімінг і Reservoir Sampling"),
                ("TextPreprocessor", "core/preprocessor.py", "Очищення тексту та емодзі"),
                ("ChannelClusterizer", "core/channel_clusterizer.py", "HDBSCAN сегментація каналів"),
                ("SemanticEmbedder", "core/semantic_embedder.py", "Ембедінги + UMAP проєкція"),
                ("PostAggregator", "core/post_aggregator.py", "Агрегація поведінки постів"),
                ("Risk & Spikes", "core/risk_scorer.py", "Risk Score та Z-score сплески"),
                ("ClusterBenchmark", "core/cluster_benchmark.py", "HDBSCAN vs K-Means vs DBSCAN"),
                ("SentimentAnalyzer", "core/sentiment_analyzer.py", "NLP-пайплайн XLM-RoBERTa"),
            ],
            accent="blue",
        )

    render_section_header("Етапи обробки даних", "End-to-End Pipeline", icon_name="activity")
    render_pipeline_flow([
        ("01 / INGEST", "DataLoader", "Потокове читання CSV та Reservoir Sampling для 79M+ постів."),
        ("02 / CLEAN", "TextPreprocessor", "Очищення URL/HTML/@mentions зі збереженням емодзі."),
        ("03 / SEGMENT", "HDBSCAN + UMAP", "Щільнісна кластеризація каналів і виділення аномалій (-1)."),
        ("04 / NLP", "XLM-RoBERTa", "Пакетна класифікація тональності мультимовних текстів."),
        ("05 / RISK", "RiskScorer & Spikes", "Розрахунок Risk Score, пошук Z-score сплесків та алерти."),
    ])


# ─────────────────────────────────────────────
# СТОРІНКА: Сегментація
# ─────────────────────────────────────────────
elif page == "Сегментація каналів":
    from dashboard.segmentation_page import show_segmentation_page
    show_segmentation_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Тональність
# ─────────────────────────────────────────────
elif page == "Аналіз тональності":
    from dashboard.sentiment_page import show_sentiment_page
    show_sentiment_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Моніторинг ризиків
# ─────────────────────────────────────────────
elif page == "Моніторинг ризиків":
    from dashboard.risk_page import show_risk_page
    show_risk_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Бенчмарк і Ablation
# ─────────────────────────────────────────────
elif page == "Бенчмарк і Ablation":
    from dashboard.benchmark_page import show_benchmark_page
    show_benchmark_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Документація
# ─────────────────────────────────────────────
elif page == "Документація":
    render_page_header(
        title="Документація та наукові засади системи",
        subtitle="Джерела даних, методологія щільнісної сегментації та інженерні принципи реалізації.",
        kicker="SENTINEL • SYSTEM SPECIFICATION",
        icon_name="book",
        badges=["Магістерська робота 2026", "SOLID Architecture", "CI Tested (15/15)"],
        visual_name="architecture_nodes",
    )

    c1, c2 = st.columns(2)
    with c1:
        render_feature_card(
            icon_name="database",
            title="Мета та корпус даних",
            tag="Zenodo 10.5281/zenodo.16949193",
            summary="Відкритий дослідницький датасет Telegram-каналів періоду 2015–2024 років.",
            bullets=[
                "66 260 нерозмічених каналів у channels.csv як первинний вхід",
                "Понад 79.5 млн повідомлень для аналізу тональності та ризиків",
                "3 074 канали leiden_clusters.csv — лише для зовнішньої валідації",
            ],
            accent="blue",
            min_height_px=215,
        )
    with c2:
        render_feature_card(
            icon_name="chart",
            title="Підсумки експериментів",
            tag="Weighted HDBSCAN",
            summary="Зважена щільнісна сегментація усуває вплив віку й перекіс за розміром каналів.",
            bullets=[
                "Weighted: Silhouette = 0.651, ARI = 0.692, Purity = 94.2%",
                "Semantic + UMAP: знижує шум до 5.4% при Purity = 85.4%",
                "HDBSCAN випереджає K-Means за ARI більш ніж у 2 рази",
            ],
            accent="emerald",
            min_height_px=215,
        )

    render_section_header("Принципи інженерної реалізації", "SOLID", icon_name="cpu")
    render_pipeline_flow([
        ("S — SRP", "Єдина відповідальність", "Кожен клас відповідає за окремий етап: завантаження, очищення, HDBSCAN, NLP або ризики."),
        ("O — OCP", "Відкритість / закритість", "Трансформерні моделі й режими ознак змінюються конфігурацією без переписування ядра."),
        ("L — LSP", "Взаємозамінність", "Бекенди ембедінгів (TF-IDF / Transformer) мають уніфікований інтерфейс fit_transform."),
        ("I — ISP", "Розділення інтерфейсів", "Незалежні API для сегментації, аналізу тональності, бенчмарку та ризик-скорингу."),
        ("D — DIP", "Інверсія залежностей", "Параметри передаються через типізовані dataclass-конфігурації (AppConfig)."),
    ])
