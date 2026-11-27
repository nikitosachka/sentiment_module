import logging
from pathlib import Path
from typing import Optional, Iterator

import pandas as pd
import numpy as np

from config import DataConfig, CONFIG

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Ефективний завантажувач великих CSV-файлів.

    Особливості:
    - Chunk-читання для файлів >1 GB (не тримає весь файл у RAM)
    - Вибір тільки потрібних колонок через usecols
    - Стратифікована або проста випадкова вибірка
    - Підтримка фільтрації за датою / каналом
    """

    def __init__(self, config: DataConfig = CONFIG.data):
        self.config = config
        self._validate_columns_cache: dict = {}

    # ------------------------------------------------------------------ #
    # Публічний API                                                        #
    # ------------------------------------------------------------------ #

    def load_sample(
        self,
        filepath: str | Path,
        sample_size: Optional[int] = None,
        stratify_by: Optional[str] = None,
        date_range: Optional[tuple[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Зчитати випадкову вибірку з великого CSV.

        Args:
            filepath:     шлях до CSV-файлу
            sample_size:  кількість рядків у вибірці (default з config)
            stratify_by:  колонка для стратифікації (напр. 'channel_id')
            date_range:   кортеж ('2022-01-01', '2023-12-31') для фільтрації

        Returns:
            pd.DataFrame з вибіркою
        """
        filepath = Path(filepath)
        sample_size = sample_size or self.config.sample_size

        logger.info(f"Завантаження файлу: {filepath} | вибірка: {sample_size}")

        # Перевіряємо доступні колонки у файлі
        available_cols = self._get_available_columns(filepath)
        usecols = [c for c in self.config.required_columns if c in available_cols]

        if not usecols:
            raise ValueError(
                f"Жодна з required_columns не знайдена у {filepath}. "
                f"Доступні: {available_cols}"
            )

        # Вибір стратегії читання залежно від розміру файлу
        file_size_mb = filepath.stat().st_size / (1024 ** 2)
        logger.info(f"Розмір файлу: {file_size_mb:.1f} MB")

        if file_size_mb > 500:
            df = self._chunk_sample(filepath, usecols, sample_size)
        else:
            df = self._direct_sample(filepath, usecols, sample_size)

        # Постобробка
        df = self._parse_dates(df)
        df = self._filter_by_date(df, date_range)
        df = self._clean_nulls(df)

        if stratify_by and stratify_by in df.columns:
            df = self._stratified_sample(df, stratify_by, sample_size)
        else:
            df = df.sample(
                n=min(sample_size, len(df)),
                random_state=self.config.random_state
            ).reset_index(drop=True)

        logger.info(f"Вибірку завантажено: {len(df)} записів, колонки: {list(df.columns)}")
        return df

    def load_clusters(self, filepath: Optional[str | Path] = None) -> pd.DataFrame:
        """Завантажити файл кластерів leiden_clusters.csv."""
        path = Path(filepath) if filepath else self.config.clusters_file
        if not path.exists():
            raise FileNotFoundError(f"Файл кластерів не знайдено: {path}")

        df = pd.read_csv(path)
        logger.info(f"Кластери завантажено: {len(df)} каналів, {df.nunique().get('cluster', '?')} кластерів")
        return df

    def iter_chunks(
        self,
        filepath: str | Path,
        chunksize: int = 10_000,
    ) -> Iterator[pd.DataFrame]:
        """
        Генератор чанків для обробки повного датасету.
        Використовується для batch-аналізу без завантаження всього файлу.
        """
        available_cols = self._get_available_columns(filepath)
        usecols = [c for c in self.config.required_columns if c in available_cols]

        for chunk in pd.read_csv(
            filepath,
            usecols=usecols,
            chunksize=chunksize,
            low_memory=False,
        ):
            yield self._parse_dates(chunk)

    # ------------------------------------------------------------------ #
    # Приватні методи                                                      #
    # ------------------------------------------------------------------ #

    def _get_available_columns(self, filepath: Path) -> list[str]:
        """Зчитати тільки заголовок CSV (дуже швидко)."""
        if str(filepath) not in self._validate_columns_cache:
            header = pd.read_csv(filepath, nrows=0)
            self._validate_columns_cache[str(filepath)] = list(header.columns)
        return self._validate_columns_cache[str(filepath)]

    def _direct_sample(
        self, filepath: Path, usecols: list, sample_size: int
    ) -> pd.DataFrame:
        """Пряме читання для файлів < 500 MB."""
        return pd.read_csv(
            filepath,
            usecols=usecols,
            low_memory=False,
            dtype={self.config.channel_column: str},
        )

    def _chunk_sample(
        self, filepath: Path, usecols: list, sample_size: int
    ) -> pd.DataFrame:
        """
        Reservoir Sampling для файлів > 500 MB.
        Гарантує рівномірну вибірку без завантаження всього файлу в пам'ять.
        """
        rng = np.random.default_rng(self.config.random_state)
        reservoir: list[pd.Series] = []
        total_rows = 0

        logger.info("Використовується Reservoir Sampling для великого файлу...")

        for chunk in pd.read_csv(
            filepath,
            usecols=usecols,
            chunksize=50_000,
            low_memory=False,
            dtype={self.config.channel_column: str},
        ):
            for _, row in chunk.iterrows():
                total_rows += 1
                if len(reservoir) < sample_size:
                    reservoir.append(row)
                else:
                    # Алгоритм Vitter's Algorithm R
                    j = rng.integers(0, total_rows)
                    if j < sample_size:
                        reservoir[j] = row

            logger.debug(f"Оброблено рядків: {total_rows:,}")

        logger.info(f"Reservoir Sampling завершено. Всього рядків у файлі: {total_rows:,}")
        return pd.DataFrame(reservoir)

    def _parse_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Конвертувати колонку дати до datetime."""
        col = self.config.date_column
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
        return df

    def _filter_by_date(
        self, df: pd.DataFrame, date_range: Optional[tuple[str, str]]
    ) -> pd.DataFrame:
        """Фільтрація за діапазоном дат."""
        if not date_range or self.config.date_column not in df.columns:
            return df
        start, end = pd.Timestamp(date_range[0], tz="UTC"), pd.Timestamp(date_range[1], tz="UTC")
        mask = (df[self.config.date_column] >= start) & (df[self.config.date_column] <= end)
        return df[mask]

    def _clean_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Видалити рядки без тексту."""
        col = self.config.text_column
        if col in df.columns:
            before = len(df)
            df = df[df[col].notna() & (df[col].str.strip() != "")]
            logger.debug(f"Видалено порожніх текстів: {before - len(df)}")
        return df

    def _stratified_sample(
        self, df: pd.DataFrame, stratify_col: str, sample_size: int
    ) -> pd.DataFrame:
        """Стратифікована вибірка — рівномірний розподіл по каналах."""
        if len(df) == 0:
            return df
        groups = df[stratify_col].nunique()
        if groups == 0:
            return df
        per_group = max(1, sample_size // groups)
        sampled = (
            df.groupby(stratify_col, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), per_group), random_state=self.config.random_state))
        )
        # Якщо отримали менше ніж потрібно — додаємо ще
        if len(sampled) < sample_size:
            remaining = df[~df.index.isin(sampled.index)]
            extra = remaining.sample(
                n=min(sample_size - len(sampled), len(remaining)),
                random_state=self.config.random_state,
            )
            sampled = pd.concat([sampled, extra])
        return sampled.sample(frac=1, random_state=self.config.random_state).reset_index(drop=True)
