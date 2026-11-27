# config.py — Централізована конфігурація модуля

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class DataConfig:
    """Конфігурація джерел даних."""
    raw_data_path: Path = Path("data/raw/")
    processed_data_path: Path = Path("data/processed/")
    channels_file: Path = Path("data/raw/channels.csv")
    clusters_file: Path = Path("data/raw/leiden_clusters.csv")
    posts_file: Path = Path("data/raw/post_texts_part_1.csv")
    post_features_cache: Path = Path("data/processed/channel_post_features.csv")
    sample_size: int = 5_000
    random_state: int = 42
    # Колонки, які зчитуємо з CSV (економія пам'яті)
    required_columns: list = field(default_factory=lambda: [
        "id", "channel_id", "date", "text", "views", "forwards"
    ])
    date_column: str = "date"
    text_column: str = "text"
    channel_column: str = "channel_id"


@dataclass
class NLPConfig:
    """Конфігурація NLP-моделей."""
    sentiment_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    toxicity_model: str = "unitary/multilingual-toxic-xlm-roberta"
    embedding_model: str = "intfloat/multilingual-e5-small"
    batch_size: int = 32
    max_length: int = 128
    device: str = "auto"  # "cpu", "cuda", "auto"
    cache_dir: Optional[Path] = Path(".model_cache")


@dataclass
class SegmentConfig:
    """Конфігурація сегментації каналів."""
    # Мітки сторін конфлікту (маппінг cluster_id → label)
    conflict_sides: dict = field(default_factory=lambda: {
        "pro_ua": "Pro-UA",
        "pro_ru": "Pro-RU",
        "neutral": "Neutral",
        "unknown": "Unknown"
    })
    min_cluster_size: int = 150  # мінімум каналів у кластері HDBSCAN (channels.csv)
    min_samples: Optional[int] = 15
    cluster_selection_method: str = "eom"  # "eom" або "leaf"
    feature_mode: str = "weighted"  # "baseline" | "weighted" | "semantic_umap" | "full_posts"
    participants_weight: float = 0.25
    semantic_backend: str = "tfidf_umap"
    umap_components: int = 3


@dataclass
class DashboardConfig:
    """Конфігурація Streamlit-дашборду."""
    title: str = "Аналіз політичних настроїв: Telegram UA/RU"
    page_icon: str = "📊"
    layout: str = "wide"
    port: int = 8501


@dataclass
class AppConfig:
    """Головна конфігурація застосунку."""
    data: DataConfig = field(default_factory=DataConfig)
    nlp: NLPConfig = field(default_factory=NLPConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    log_level: str = "INFO"


# Singleton-конфігурація для використання у всіх модулях
CONFIG = AppConfig()
