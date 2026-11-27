# Запуск: streamlit run dashboard/main.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Аналіз політичних настроїв",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Навігація
# ─────────────────────────────────────────────
NAV_OPTIONS = [
    "🏠 Головна",
    "🔬 Сегментація каналів",
    "💬 Аналіз тональності",
    "⚠️ Ризики та Live-аналіз",
    "⚖️ Бенчмарк кластеризації",
    "📖 Про модуль",
]
st.session_state.setdefault("nav", "🏠 Головна")


def _go_to(target: str) -> None:
    st.session_state["nav"] = target


with st.sidebar:
    st.title("📡 Sentiment Monitor")
    st.caption("Магістерська робота")
    st.divider()

    page = st.radio(
        "Розділ",
        options=NAV_OPTIONS,
        key="nav",
        label_visibility="collapsed",
    )

    st.divider()

# ─────────────────────────────────────────────
# СТОРІНКА: Головна
# ─────────────────────────────────────────────
if page == "🏠 Головна":
    st.title("📡 Моніторинг політичних настроїв")
    st.subheader("Курсова робота: Розробка програмного модуля сегментації та аналізу політичних настроїв у соціальних мережах")
    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🔬 Сегментація")
        st.markdown("""
        Автоматична кластеризація сирих каналів
        (`channels.csv`) на основі ознак:
        - Мовний та алфавітний профіль (`uk`/`ru`/латиниця)
        - Масштаб аудиторії та структура опису
        - Вік каналу
        - HDBSCAN алгоритм (щільнісна кластеризація)
        - Автоматичне виявлення аномалій (`-1`)
        """)
        st.button(
            "Відкрити →",
            key="btn_seg",
            on_click=_go_to,
            args=("🔬 Сегментація каналів",),
        )

    with col2:
        st.markdown("### 💬 Аналіз тональності")
        st.markdown("""
        Sentiment analysis постів за допомогою
        мультимовної NLP моделі:
        - XLM-RoBERTa (Cardiff NLP)
        - Positive / Neutral / Negative
        - Розбивка по сторонах конфлікту
        - Динаміка у часі
        - 500–1000 постів за запит
        """)
        st.button(
            "Відкрити →",
            key="btn_sent",
            on_click=_go_to,
            args=("💬 Аналіз тональності",),
        )

    with col3:
        st.markdown("### ⚠️ Ризики та бенчмарк")
        st.markdown("""
        Інструменти ризик-моніторингу:
        - Індекс ризику (`RiskScorer`, 0–100)
        - Детектор сплесків (`SpikeDetector`)
        - Live-перевірка тексту
        - Порівняння HDBSCAN vs K-Means vs DBSCAN
        """)
        st.button(
            "Відкрити ризики →",
            key="btn_risk",
            on_click=_go_to,
            args=("⚠️ Ризики та Live-аналіз",),
        )

    st.divider()

    # Архітектура
    st.subheader("🏗️ Архітектура модуля")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        **Модулі системи:**

        | Модуль | Файл | Відповідальність |
        |--------|------|-----------------|
        | DataLoader | `core/data_loader.py` | Завантаження CSV, Reservoir Sampling |
        | TextPreprocessor | `core/preprocessor.py` | Очищення тексту |
        | ChannelClusterizer | `core/channel_clusterizer.py` | HDBSCAN сегментація |
        | ChannelSemanticEmbedder | `core/semantic_embedder.py` | Ембедінги + UMAP проєкція |
        | PostBehaviorAggregator | `core/post_aggregator.py` | Потокова агрегація ознак постів |
        | RiskScorer / SpikeDetector | `core/risk_scorer.py` | Оцінка ризиків, детектор сплесків |
        | ClusteringBenchmark | `core/cluster_benchmark.py` | HDBSCAN vs K-Means vs DBSCAN + Ablation |
        | SentimentAnalyzer | `core/sentiment_analyzer.py` | NLP тональність |
        | Dashboard | `dashboard/` | Streamlit візуалізація |
        """)

    with col_b:
        st.markdown("""
        **Технологічний стек:**

        | Компонент | Технологія |
        |-----------|-----------|
        | Мова | Python 3.10+ |
        | ML | Scikit-learn |
        | Зменшення розмірності | UMAP (`umap-learn`) |
        | NLP | HuggingFace Transformers |
        | Модель | XLM-RoBERTa |
        | UI | Streamlit |
        | Візуалізація | Plotly |
        | Дані | Zenodo (79M постів) |
        """)


# ─────────────────────────────────────────────
# СТОРІНКА: Сегментація
# ─────────────────────────────────────────────
elif page == "🔬 Сегментація каналів":
    from dashboard.segmentation_page import show_segmentation_page
    show_segmentation_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Тональність
# ─────────────────────────────────────────────
elif page == "💬 Аналіз тональності":
    from dashboard.sentiment_page import show_sentiment_page
    show_sentiment_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Ризики та Live-аналіз
# ─────────────────────────────────────────────
elif page == "⚠️ Ризики та Live-аналіз":
    from dashboard.risk_page import show_risk_page
    show_risk_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Бенчмарк кластеризації
# ─────────────────────────────────────────────
elif page == "⚖️ Бенчмарк кластеризації":
    from dashboard.benchmark_page import show_benchmark_page
    show_benchmark_page()


# ─────────────────────────────────────────────
# СТОРІНКА: Про модуль
# ─────────────────────────────────────────────
elif page == "📖 Про модуль":
    st.title("📖 Про програмний модуль")
    st.divider()

    st.markdown("""
    ## Мета роботи
    Розробка програмного модуля для автоматичної сегментації
    Telegram-каналів та аналізу політичних настроїв у контексті
    українсько-російського збройного конфлікту.

    ## Джерело даних
    Датасет містить сирі метадані **66,260 Telegram-каналів** (`channels.csv`),
    пов'язаних з українсько-російським конфліктом за період 2015–2024,
    а також понад 79 мільйонів постів. Окремо файл `leiden_clusters.csv`
    (3,074 розмічених канали) використовується лише як зовнішній еталон для валідації.

    ## Методологія сегментації
    1. Витяг ознак із сирих метаданих та текстів `channels.csv` (`title`, `about`, `participants_count`, `date`)
    2. Інженерія ознак: частки алфавіту та мов (`cyrillic_ratio`, `uk_ratio`, `ru_ratio`), `log1p`, вік каналу
    3. Стандартизація ознак (`StandardScaler`)
    4. Щільнісна кластеризація **HDBSCAN** без фіксованого `k` та з виділенням аномалій (`-1`)
    5. Зовнішня валідація на перетині з Leiden: **ARI ≈ 0.45–0.49**, **NMI ≈ 0.40–0.44**

    ## Методологія аналізу тональності
    1. Вибірка постів з текстових файлів
    2. Очищення тексту (URL, mentions, HTML)
    3. Аналіз мультимовною моделлю XLM-RoBERTa
    4. Агрегація результатів по сегментах каналів
    5. Візуалізація динаміки у часі

    ## Ключові результати

    ### Сегментація каналів
    - Сегментація виконується безпосередньо на нерозміченому масиві **`channels.csv` (66,260 каналів)**
    - HDBSCAN виокремлює стійкі мовно-структурні кластери (україномовні, російськомовні, іншомовні тощо) без витоку міток Leiden
    - Автоматично ізолюються аномальні / прикордонні канали (`-1`, ~10–12%) для пріоритетного моніторингу ризиків
    - На перетині з еталоном `leiden_clusters.csv` алгоритм демонструє узгодженість **ARI ≈ 0.45–0.49**, **NMI ≈ 0.40–0.44**

    ### Аналіз тональності
    - Pro-Ukrainian канали: **41.2%** негативних постів
    - Pro-Russian канали: **23.0%** негативних постів
    - Загальний розподіл: 58.6% нейтральних, 23.6% негативних, 17.8% позитивних
    - Pro-Ukrainian канали демонструють вищий рівень негативної тональності

    ## Принципи розробки
    Модуль розроблено згідно з принципами **SOLID**:
    - **S** — кожен клас має одну зону відповідальності
    - **O** — модель NLP замінюється без зміни коду
    - **L** — компоненти взаємозамінні
    - **I** — окремі інтерфейси для різних задач
    - **D** — залежності передаються через конструктор
    """)

    st.divider()
    st.caption("Розроблено як магістерська робота | 2026")