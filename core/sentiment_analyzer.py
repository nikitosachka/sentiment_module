# core/sentiment_analyzer.py — NLP Pipeline для аналізу тональності
# Принцип SRP + OCP: можна замінити модель без зміни інтерфейсу

import logging
from typing import Optional

import pandas as pd
import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
)
from tqdm import tqdm

from config import NLPConfig, CONFIG

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Аналіз тональності за допомогою мультимовної моделі
    cardiffnlp/twitter-xlm-roberta-base-sentiment.

    Мітки моделі:
        - negative  → негативна тональність
        - neutral   → нейтральна
        - positive  → позитивна

    Особливості реалізації:
        - Batch-обробка для GPU/CPU ефективності
        - Lazy loading — модель завантажується при першому виклику
        - Кешування результатів опціонально
        - Повертає як мітку, так і confidence scores
    """

    # Маппінг міток моделі → уніфіковані мітки системи
    LABEL_MAP = {
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
        # Альтернативні назви деяких чекпоінтів (регістронезалежні)
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "LABEL_0": "negative",
        "LABEL_1": "neutral",
        "LABEL_2": "positive",
    }

    def __init__(self, config: NLPConfig = CONFIG.nlp):
        self.config = config
        self._pipeline = None  # Lazy initialization
        self._device = self._resolve_device(config.device)

    # ------------------------------------------------------------------ #
    # Публічний API                                                        #
    # ------------------------------------------------------------------ #

    def analyze_batch(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> list[dict]:
        """
        Аналіз списку текстів.

        Returns:
            Список словників: [{"label": str, "score": float,
                                 "neg": float, "neu": float, "pos": float}]
        """
        pipe = self._get_pipeline()
        results = []

        # Розбиваємо на батчі для контролю пам'яті
        batches = [
            texts[i : i + self.config.batch_size]
            for i in range(0, len(texts), self.config.batch_size)
        ]

        iterator = tqdm(batches, desc="Sentiment Analysis") if show_progress else batches

        for batch in iterator:
            try:
                # top_k=None повертає scores для ВСІХ класів
                raw = pipe(
                    batch,
                    truncation=True,
                    max_length=self.config.max_length,
                    top_k=None,
                )
                for item_scores in raw:
                    results.append(self._parse_scores(item_scores))
            except Exception as e:
                logger.warning(f"Помилка батч-обробки: {e}. Заповнення None.")
                results.extend([self._null_result()] * len(batch))

        return results

    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
    ) -> pd.DataFrame:
        """
        Додати колонки тональності до DataFrame.

        Додає колонки:
            sentiment        — мітка (negative/neutral/positive)
            sentiment_score  — confidence основної мітки
            sent_neg         — ймовірність негативного
            sent_neu         — ймовірність нейтрального
            sent_pos         — ймовірність позитивного
        """
        texts = df[text_col].fillna("").tolist()
        logger.info(f"Аналіз тональності: {len(texts)} текстів")

        results = self.analyze_batch(texts)
        results_df = pd.DataFrame(results)

        df = df.copy()
        df["sentiment"] = results_df["label"].values
        df["sentiment_score"] = results_df["score"].values
        df["sent_neg"] = results_df["neg"].values
        df["sent_neu"] = results_df["neu"].values
        df["sent_pos"] = results_df["pos"].values

        # Підсумкова статистика
        dist = df["sentiment"].value_counts(normalize=True).mul(100).round(1)
        logger.info(f"Розподіл тональності:\n{dist.to_string()}")

        return df

    # ------------------------------------------------------------------ #
    # Приватні методи                                                      #
    # ------------------------------------------------------------------ #

    def _get_pipeline(self):
        """Lazy loading моделі — завантажується тільки при першому виклику."""
        if self._pipeline is None:
            logger.info(
                f"Завантаження моделі: {self.config.sentiment_model} "
                f"| device: {self._device}"
            )
            self._pipeline = pipeline(
                task="text-classification",
                model=self.config.sentiment_model,
                tokenizer=self.config.sentiment_model,
                device=self._device,
                model_kwargs={"cache_dir": str(self.config.cache_dir)},
            )
            logger.info("Модель завантажена успішно ✓")
        return self._pipeline

    def _parse_scores(self, item_scores: list[dict]) -> dict:
        """Перетворити сирий вивід pipeline у уніфікований словник."""
        score_map = {
            self.LABEL_MAP.get(s["label"].lower(), s["label"].lower()): s["score"]
            for s in item_scores
        }
        best = max(item_scores, key=lambda x: x["score"])
        return {
            "label": self.LABEL_MAP.get(best["label"].lower(), best["label"].lower()),
            "score": best["score"],
            "neg": score_map.get("negative", 0.0),
            "neu": score_map.get("neutral", 0.0),
            "pos": score_map.get("positive", 0.0),
        }

    @staticmethod
    def _null_result() -> dict:
        return {"label": None, "score": None, "neg": None, "neu": None, "pos": None}

    @staticmethod
    def _resolve_device(device: str) -> int:
        """Визначити пристрій: -1=CPU, 0=GPU."""
        if device == "auto":
            return 0 if torch.cuda.is_available() else -1
        if device == "cuda":
            return 0
        return -1  # CPU
