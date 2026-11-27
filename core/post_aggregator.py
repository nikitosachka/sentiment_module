"""
core/post_aggregator.py — Потоковий агрегатор поведінкових ознак із масиву постів.

Зчитує великі CSV-файли з постами (наприклад, post_texts_part_1.csv) чанками
та обчислює агреговані на рівні каналу (peer_id) мовні й ризикові співвідношення,
які кешуються на диск для повторного використання у ChannelClusterizer.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

POST_FEATURE_COLUMNS = [
    "post_uk_ratio",
    "post_ru_ratio",
    "v_ukraine_ratio",
    "war_vs_svo_ratio",
    "post_toxic_rate",
    "post_avg_len",
]

POST_FEATURE_DEFAULTS = {
    "post_uk_ratio": 0.5,
    "post_ru_ratio": 0.5,
    "v_ukraine_ratio": 0.5,
    "war_vs_svo_ratio": 0.5,
    "post_toxic_rate": 0.0,
    "post_avg_len": 0.0,
}


class PostBehaviorAggregator:
    """
    Потоковий агрегатор поведінкових і лексичних ознак постів на рівні каналу.
    """

    _UK_CHAR_RE = re.compile(r"[іїєґІЇЄҐ]")
    _RU_CHAR_RE = re.compile(r"[ыэёъЫЭЁЪ]")
    _V_UKR_RE = re.compile(r"\bв\s+укра[їи]н", re.IGNORECASE)
    _NA_UKR_RE = re.compile(r"\bна\s+укра[їи]н", re.IGNORECASE)
    _WAR_RE = re.compile(r"війн|войн", re.IGNORECASE)
    _SVO_RE = re.compile(r"\bсво\b", re.IGNORECASE)
    _TOXIC_RE = re.compile(
        r"укроп|хохл|хохол|русн|рашист|свинособак|мразь|тварь|покидьк|здохн|сдохн|бидло|быдло|ідіот|нацист|фашист",
        re.IGNORECASE,
    )

    def aggregate_posts(
        self,
        posts_path: str | Path,
        cache_path: Optional[str | Path] = None,
        chunksize: int = 50_000,
        max_rows: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Потоково агрегувати пости з CSV у поведінкові ознаки каналів.
        """
        path = Path(posts_path)
        if not path.exists():
            raise FileNotFoundError(f"Файл постів не знайдено: {path}")

        header = pd.read_csv(path, nrows=0)
        cols = list(header.columns)
        id_col = "peer_id" if "peer_id" in cols else ("channel_id" if "channel_id" in cols else None)
        text_col = "message" if "message" in cols else ("text" if "text" in cols else None)
        if not id_col or not text_col:
            raise ValueError(
                f"У {path} очікуються колонки peer_id/channel_id та message/text. Наявні: {cols}"
            )

        accum_parts: list[pd.DataFrame] = []
        rows_read = 0

        for chunk in pd.read_csv(
            path,
            usecols=[id_col, text_col],
            chunksize=chunksize,
            dtype={id_col: str},
            low_memory=False,
        ):
            if max_rows is not None and rows_read >= max_rows:
                break
            if max_rows is not None and rows_read + len(chunk) > max_rows:
                chunk = chunk.iloc[: max_rows - rows_read]
            rows_read += len(chunk)

            chunk = chunk[chunk[id_col].notna()].copy()
            if chunk.empty:
                continue

            txt = chunk[text_col].fillna("").astype(str)
            stats = pd.DataFrame({
                "peer_id": chunk[id_col].astype(str).str.strip().values,
                "post_count_obs": 1,
                "total_chars": txt.str.len().to_numpy(),
                "uk_chars": txt.str.count(self._UK_CHAR_RE).to_numpy(),
                "ru_chars": txt.str.count(self._RU_CHAR_RE).to_numpy(),
                "v_ukraine": txt.str.count(self._V_UKR_RE).to_numpy(),
                "na_ukraine": txt.str.count(self._NA_UKR_RE).to_numpy(),
                "war_cnt": txt.str.count(self._WAR_RE).to_numpy(),
                "svo_cnt": txt.str.count(self._SVO_RE).to_numpy(),
                "toxic_cnt": txt.str.contains(self._TOXIC_RE, regex=True).to_numpy().astype(int),
            })
            accum_parts.append(stats.groupby("peer_id", as_index=False).sum())

        if not accum_parts:
            empty_cols = ["peer_id", "post_count_obs"] + POST_FEATURE_COLUMNS
            return pd.DataFrame(columns=empty_cols)

        agg = pd.concat(accum_parts, ignore_index=True).groupby("peer_id", as_index=False).sum()

        lang_tot = agg["uk_chars"] + agg["ru_chars"]
        agg["post_uk_ratio"] = np.where(lang_tot > 0, agg["uk_chars"] / lang_tot.clip(lower=1), 0.5)
        agg["post_ru_ratio"] = np.where(lang_tot > 0, agg["ru_chars"] / lang_tot.clip(lower=1), 0.5)

        ukr_prep_tot = agg["v_ukraine"] + agg["na_ukraine"]
        agg["v_ukraine_ratio"] = np.where(
            ukr_prep_tot > 0, agg["v_ukraine"] / ukr_prep_tot.clip(lower=1), 0.5
        )

        war_tot = agg["war_cnt"] + agg["svo_cnt"]
        agg["war_vs_svo_ratio"] = np.where(
            war_tot > 0, agg["war_cnt"] / war_tot.clip(lower=1), 0.5
        )

        posts_n = agg["post_count_obs"].clip(lower=1)
        agg["post_toxic_rate"] = (agg["toxic_cnt"] / posts_n).round(4)
        agg["post_avg_len"] = np.log1p(agg["total_chars"] / posts_n).round(4)

        for col in ("post_uk_ratio", "post_ru_ratio", "v_ukraine_ratio", "war_vs_svo_ratio"):
            agg[col] = agg[col].round(4)

        result = agg[["peer_id", "post_count_obs"] + POST_FEATURE_COLUMNS].copy()

        if cache_path:
            cpath = Path(cache_path)
            cpath.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(cpath, index=False)
            logger.info(f"Агреговані ознаки постів збережено у кеш: {cpath} ({len(result):,} каналів)")

        return result

    def load_or_aggregate(
        self,
        posts_path: Optional[str | Path],
        cache_path: str | Path = "data/processed/channel_post_features.csv",
        force_recompute: bool = False,
    ) -> Optional[pd.DataFrame]:
        """
        Завантажити кешовані ознаки постів або перерахувати їх із файлу постів.
        Якщо жоден файл недоступний — повертає None без винятку.
        """
        cpath = Path(cache_path)
        if cpath.exists() and not force_recompute:
            logger.info(f"Завантаження кешу поведінкових ознак постів: {cpath}")
            df = pd.read_csv(cpath, dtype={"peer_id": str})
            df["peer_id"] = df["peer_id"].astype(str).str.strip()
            return df

        if posts_path and Path(posts_path).exists():
            return self.aggregate_posts(posts_path, cache_path=cpath)

        logger.info("Файл постів і кеш поведінкових ознак відсутні — режим без ознак постів.")
        return None
