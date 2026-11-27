# pipeline.py — Головний оркестратор (Facade pattern)
# Об'єднує всі модулі в єдиний виклик

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from config import AppConfig, CONFIG
from core.data_loader import DataLoader
from core.preprocessor import TextPreprocessor
from core.sentiment_analyzer import SentimentAnalyzer
from core.segmentor import ChannelSegmentor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


class SentimentPipeline:
    """
    Фасад над усіма компонентами системи.

    Використання:
        pipeline = SentimentPipeline()
        df, stats = pipeline.run("data/raw/posts.csv", "data/leiden_clusters.csv")
    """

    def __init__(self, config: AppConfig = CONFIG):
        self.config = config
        self.loader      = DataLoader(config.data)
        self.preprocessor = TextPreprocessor()
        self.analyzer    = SentimentAnalyzer(config.nlp)
        self.segmentor   = ChannelSegmentor(config.segment)

    def run(
        self,
        data_path: str | Path,
        clusters_path: Optional[str | Path] = None,
        sample_size: Optional[int] = None,
        date_range: Optional[tuple[str, str]] = None,
        save_to: Optional[str | Path] = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Виконати повний pipeline аналізу.

        Args:
            data_path:      CSV із постами
            clusters_path:  leiden_clusters.csv
            sample_size:    розмір вибірки
            date_range:     ('YYYY-MM-DD', 'YYYY-MM-DD')
            save_to:        зберегти результат у CSV

        Returns:
            (df_enriched, cluster_stats)
        """
        logger.info("=" * 60)
        logger.info("ЗАПУСК SENTIMENT PIPELINE")
        logger.info("=" * 60)

        # Крок 1: Завантаження
        logger.info("[1/4] Завантаження та вибірка даних...")
        df = self.loader.load_sample(
            filepath=data_path,
            sample_size=sample_size,
            date_range=date_range,
        )

        # Крок 2: Очищення тексту
        logger.info("[2/4] Попередня обробка тексту...")
        df = self.preprocessor.process_dataframe(df)

        # Крок 3: Sentiment Analysis
        logger.info("[3/4] Аналіз тональності (NLP)...")
        df = self.analyzer.analyze_dataframe(df)

        # Крок 4: Сегментація
        cluster_path = clusters_path or self.config.data.clusters_file
        logger.info(f"[4/4] Сегментація каналів (кластери: {cluster_path})...")
        clusters_df = self.loader.load_clusters(cluster_path)
        self.segmentor.load_clusters(clusters_df)
        df = self.segmentor.enrich_dataframe(df)
        stats = self.segmentor.get_cluster_stats(df)

        # Збереження
        if save_to:
            output_path = Path(save_to)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info(f"Результати збережено: {output_path}")

        logger.info("=" * 60)
        logger.info(f"PIPELINE ЗАВЕРШЕНО | Оброблено постів: {len(df):,}")
        logger.info("=" * 60)

        return df, stats


# ─────────────────────────────────────────────
# Точка входу для тестування з командного рядка
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sentiment Analysis Pipeline")
    parser.add_argument("--data",     required=True,  help="Шлях до CSV з постами")
    parser.add_argument("--clusters", required=True,  help="Шлях до leiden_clusters.csv")
    parser.add_argument("--sample",   type=int, default=5000, help="Розмір вибірки")
    parser.add_argument("--output",   default="data/processed/results.csv")
    parser.add_argument("--date-from", default=None)
    parser.add_argument("--date-to",   default=None)
    args = parser.parse_args()

    date_range = None
    if args.date_from and args.date_to:
        date_range = (args.date_from, args.date_to)

    pipeline = SentimentPipeline()
    df, stats = pipeline.run(
        data_path=args.data,
        clusters_path=args.clusters,
        sample_size=args.sample,
        date_range=date_range,
        save_to=args.output,
    )

    print("\n📊 Топ-5 кластерів за кількістю постів:")
    print(stats.head(5).to_string(index=False))
