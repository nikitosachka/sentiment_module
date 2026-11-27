import re
import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Очищення та нормалізація тексту для Telegram-повідомлень.

    Pipeline:
    1. Видалення URL, mention (@user), хештегів
    2. Видалення HTML-тегів та Markdown
    3. Нормалізація пробілів та спеціальних символів
    4. Опціональна лематизація (spacy)
    5. Усічення до max_length токенів

    Важливо: для sentiment-моделі НЕ видаляємо емодзі та
    пунктуацію — вони несуть емоційну інформацію.
    """

    # Регулярні вирази — компілюємо один раз
    _URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    _MENTION_RE = re.compile(r"@\w+")
    _HASHTAG_RE = re.compile(r"#(\w+)")
    _HTML_RE = re.compile(r"<[^>]+>")
    _WHITESPACE_RE = re.compile(r"\s+")
    _FORWARD_HEADER_RE = re.compile(
        r"Forwarded from.*?\n|⬆️.*?\n|Переслано з.*?\n", re.IGNORECASE
    )

    def __init__(
        self,
        remove_urls: bool = True,
        remove_mentions: bool = True,
        keep_hashtag_text: bool = True,  # #Україна → Україна
        min_length: int = 10,
        max_length: int = 512,
    ):
        self.remove_urls = remove_urls
        self.remove_mentions = remove_mentions
        self.keep_hashtag_text = keep_hashtag_text
        self.min_length = min_length
        self.max_length = max_length

    def clean(self, text: str) -> Optional[str]:
        """
        Очистити один рядок тексту.

        Returns:
            Очищений текст або None якщо текст занадто короткий.
        """
        if not isinstance(text, str) or not text.strip():
            return None

        # 1. Заголовки forwarded-повідомлень
        text = self._FORWARD_HEADER_RE.sub("", text)

        # 2. HTML
        text = self._HTML_RE.sub("", text)

        # 3. URLs
        if self.remove_urls:
            text = self._URL_RE.sub("", text)

        # 4. Mentions
        if self.remove_mentions:
            text = self._MENTION_RE.sub("", text)

        # 5. Хештеги → текст або видалити
        if self.keep_hashtag_text:
            text = self._HASHTAG_RE.sub(r"\1", text)
        else:
            text = self._HASHTAG_RE.sub("", text)

        # 6. Нормалізація пробілів
        text = self._WHITESPACE_RE.sub(" ", text).strip()

        # 7. Усічення до max_length символів (не токенів — токени рахує модель)
        text = text[: self.max_length]

        # 8. Фільтр коротких текстів
        if len(text) < self.min_length:
            return None

        return text

    def process_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str = "text",
        output_col: str = "clean_text",
    ) -> pd.DataFrame:
        """
        Застосувати очищення до колонки DataFrame.

        Returns:
            DataFrame з новою колонкою clean_text; рядки без тексту видалені.
        """
        df = df.copy()
        df[output_col] = df[text_col].apply(self.clean)

        before = len(df)
        df = df[df[output_col].notna()].reset_index(drop=True)
        removed = before - len(df)

        logger.info(
            f"Preprocessing завершено: {len(df)} текстів оброблено, "
            f"{removed} видалено (занадто короткі або порожні)"
        )
        return df
