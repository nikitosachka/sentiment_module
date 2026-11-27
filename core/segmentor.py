import logging
from typing import Optional
from pathlib import Path
import pandas as pd
import numpy as np

from config import SegmentConfig, CONFIG

logger = logging.getLogger(__name__)

REQUIRED_CLUSTER_COLS = ["channel_id", "cluster"]


class ChannelSegmentor:
    """
    Сегментація Telegram-каналів на основі кластерів Leiden або HDBSCAN.
    Прив'язує cluster_id та ідеологічну орієнтацію (Pro-UA / Pro-RU / Neutral)
    до кожного посту у вибірці.
    """

    def __init__(self, config: SegmentConfig = CONFIG.segment):
        self.config = config
        self._cluster_df: Optional[pd.DataFrame] = None
        self._side_mapping: dict = {}

    def load_clusters(self, clusters_df: pd.DataFrame) -> "ChannelSegmentor":
        """
        Завантажити та підготувати таблицю кластерів.
        """
        for col in REQUIRED_CLUSTER_COLS:
            if col not in clusters_df.columns:
                raise ValueError(f"Обов'язкова колонка '{col}' відсутня у таблиці кластерів")

        df = clusters_df.copy()
        df["channel_id"] = df["channel_id"].astype(str)

        if "side" in df.columns:
            self._side_mapping = (
                df.set_index("channel_id")["side"]
                .drop_duplicates()
                .to_dict()
            )
        else:
            self._side_mapping = self._auto_assign_sides(df)

        self._cluster_df = df
        logger.info(f"Завантажено кластери для {len(df)} каналів")
        return self

    def enrich_dataframe(
        self, df: pd.DataFrame, channel_col: str = "channel_id"
    ) -> pd.DataFrame:
        """
        Збагатити датафрейм постів інформацією про кластер та сторону конфлікту.
        """
        if self._cluster_df is None:
            raise RuntimeError("Спочатку викличте load_clusters()")

        res = df.copy()
        res[channel_col] = res[channel_col].astype(str)

        # Мерджимо кластери
        merged = res.merge(
            self._cluster_df[[channel_col, "cluster"]].drop_duplicates(),
            on=channel_col,
            how="left"
        )
        merged["side"] = merged[channel_col].map(self._side_mapping).fillna("unknown")

        n_matched = merged["cluster"].notna().sum()
        logger.info(f"Збагачено: {n_matched}/{len(merged)} постів отримали кластер")
        return merged

    def get_cluster_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Розрахувати підсумкову статистику тональності по кластерах та сторонах.
        """
        required = ["cluster", "side", "sentiment"]
        for r in required:
            if r not in df.columns:
                return pd.DataFrame()

        stats = (
            df.groupby(["cluster", "side"])
            .agg(
                count=("sentiment", "count"),
                neg_pct=("sent_neg", lambda x: round(x.mean() * 100, 1) if len(x) else 0),
                neu_pct=("sent_neu", lambda x: round(x.mean() * 100, 1) if len(x) else 0),
                pos_pct=("sent_pos", lambda x: round(x.mean() * 100, 1) if len(x) else 0),
                avg_score=("sentiment_score", lambda x: round(x.mean(), 3) if len(x) else 0),
            )
            .reset_index()
            .sort_values("count", ascending=False)
        )
        return stats

    def _auto_assign_sides(self, df: pd.DataFrame) -> dict:
        """Автоматичне призначення сторін за ID кластера за відсутності колонки side."""
        sides = ["pro_ua", "neutral", "pro_ru"]
        clusters = sorted(df["cluster"].unique())
        mapping = {}
        for idx, cl in enumerate(clusters):
            label = sides[idx % len(sides)]
            mapping[cl] = self.config.conflict_sides.get(label, "Unknown")
        return {
            str(row["channel_id"]): mapping.get(row["cluster"], "Unknown")
            for _, row in df.iterrows()
        }
