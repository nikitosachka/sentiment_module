"""
core/risk_scorer.py — Модуль оцінювання інформаційних ризиків та детекції сплесків.

Компоненти:
    - RiskConfig: налаштування порогів і ваг індексу ризику
    - RiskScorer: розрахунок інтегрального Risk Score (0..100) для каналів і текстів
    - SpikeDetector: статистичне виявлення аномальних сплесків негативу у часі (rolling Z-score)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from core.preprocessor import TextPreprocessor

logger = logging.getLogger(__name__)


@dataclass
class RiskConfig:
    """Конфігурація ваг і порогів оцінювання інформаційних ризиків."""

    medium_threshold: float = 35.0
    high_threshold: float = 60.0
    critical_threshold: float = 80.0

    anomaly_weight: float = 35.0
    reach_weight: float = 20.0
    fake_weight: float = 25.0
    opacity_weight: float = 10.0
    lexical_weight: float = 15.0


class RiskScorer:
    """
    Оцінювання інформаційних ризиків для Telegram-каналів (після HDBSCAN)
    та для окремих текстових повідомлень у режимі реального часу.
    """

    # Патерни лексико-символьних тригерів для профілювання каналів
    _CHANNEL_CUE_PATTERNS = [
        re.compile(r"🅉|⚡|🔞|‼️|🚨"),
        re.compile(r"\bсво\b|войн|війн|фронт|\bднр\b|\bлнр\b", re.IGNORECASE),
        re.compile(r"груз\s*200|18\+|шок|срочно|терміново|фейк", re.IGNORECASE),
        re.compile(r"удар|обстріл|обстрел|ракет|дрон", re.IGNORECASE),
    ]
    _BOT_INVITE_RE = re.compile(r"@\w*bot\b|t\.me/\+", re.IGNORECASE)

    # Лексикони для швидкої оцінки окремих повідомлень (UK / RU / EN)
    _NEGATIVE_TERMS = (
        "обстріл", "обстрел", "вибух", "взрыв", "загибл", "погиб", "руйнуван",
        "атака", "тривога", "паніка", "паника", "криза", "катастрофа", "війна",
        "война", "смерть", "поранен", "трагедія", "удар", "знищен", "кров",
        "страх", "погроз", "небезпек", "crisis", "attack", "war", "killed",
        "disaster", "danger", "threat",
    )
    _TOXIC_TERMS = (
        "укроп", "хохол", "хохл", "русня", "рашист", "свинособак", "орк",
        "нацист", "фашист", "мразь", "тварь", "покидьк", "сдохн", "здохн",
        "знищити всіх", "убить всех", "вбивати", "бидло", "быдло", "ідіот",
        "тупий", "ненавиджу", "ненавижу", "hate", "scum", "vermin", "kill",
    )
    _MANIPULATION_TERMS = (
        "терміново", "срочно", "шок", "сенсація", "сенсация", "фейк",
        "максимальний репост", "максимальный репост", "молния", "блискавка",
        "увага всім", "внимание всем", "секретно", "правду приховують",
        "влада бреше", "скрывают правду", "распространите", "поширте",
    )
    _POSITIVE_TERMS = (
        "дякуємо", "спасибо", "успіх", "успех", "перемога", "победа",
        "відновлен", "допомога", "помощь", "підтримк", "розвиток", "відкриття",
        "чудово", "радість", "добро", "врятували", "гуманітарн", "подяка",
        "thank", "success", "support", "great", "good",
    )
    _SYMBOL_CUE_RE = re.compile(r"🅉|🔞|‼️|🚨|☢️|⚠️")
    _EXCL_QUEST_RE = re.compile(r"[!?]{3,}")

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self._preprocessor = TextPreprocessor(min_length=1, max_length=1024)

    # ------------------------------------------------------------------ #
    # Оцінка каналів (після HDBSCAN)                                      #
    # ------------------------------------------------------------------ #

    def score_channels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Розрахувати інтегральний індекс ризику (0..100) для кожного каналу.
        """
        res = df.copy()
        n = len(res)
        if n == 0:
            res["risk_score"] = pd.Series(dtype=float)
            res["risk_level"] = pd.Series(dtype=str)
            res["risk_factors"] = pd.Series(dtype=str)
            return res

        cfg = self.config

        # 1. Аномальність за HDBSCAN (0..35)
        if "is_noise" in res.columns:
            is_noise = res["is_noise"].fillna(False).astype(bool).to_numpy()
        elif "cluster_own" in res.columns:
            is_noise = (res["cluster_own"].fillna(0) == -1).to_numpy()
        else:
            is_noise = np.zeros(n, dtype=bool)

        if "cluster_prob" in res.columns:
            prob = pd.to_numeric(res["cluster_prob"], errors="coerce").fillna(0.5).clip(0.0, 1.0).to_numpy()
        else:
            prob = np.ones(n, dtype=float)

        anomaly_pts = np.where(is_noise, cfg.anomaly_weight, (1.0 - prob) * 22.0)
        anomaly_pts = np.clip(anomaly_pts, 0.0, cfg.anomaly_weight)

        # 2. Масштаб охоплення (0..20)
        if "log_participants" in res.columns:
            log_part = pd.to_numeric(res["log_participants"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        elif "participants_count" in res.columns:
            part_vals = pd.to_numeric(res["participants_count"], errors="coerce").fillna(0.0).clip(lower=0.0)
            log_part = np.log1p(part_vals.to_numpy())
        else:
            log_part = np.zeros(n, dtype=float)

        reach_pts = np.clip(log_part / 14.0, 0.0, 1.0) * cfg.reach_weight

        # 3. Статус fake (0..25)
        if "fake" in res.columns:
            fake_str = res["fake"].astype(str).str.strip().str.lower()
            is_fake = (res["fake"].notna() & fake_str.isin(["true", "1"])).to_numpy()
        else:
            is_fake = np.zeros(n, dtype=bool)
        fake_pts = np.where(is_fake, cfg.fake_weight, 0.0)

        # 4. Структурна непрозорість / бот- і інвайт-посилання (0..10)
        about_s = (
            res["about"].fillna("").astype(str)
            if "about" in res.columns
            else pd.Series("", index=res.index)
        )
        part_num = (
            pd.to_numeric(res["participants_count"], errors="coerce").fillna(0.0)
            if "participants_count" in res.columns
            else pd.Series(0.0, index=res.index)
        )
        empty_large = ((about_s.str.strip() == "") & (part_num >= 1000)).to_numpy()
        has_bot_invite = about_s.str.contains(self._BOT_INVITE_RE, regex=True).to_numpy()
        opacity_pts = np.clip(
            np.where(empty_large, 6.0, 0.0) + np.where(has_bot_invite, 4.0, 0.0),
            0.0,
            cfg.opacity_weight,
        )

        # 5. Лексико-символьні маркери + опціональні NLP-ознаки (0..15+)
        title_s = (
            res["title"].fillna("").astype(str)
            if "title" in res.columns
            else pd.Series("", index=res.index)
        )
        combined_text = title_s + " " + about_s
        cue_hits = np.zeros(n, dtype=int)
        for pat in self._CHANNEL_CUE_PATTERNS:
            cue_hits += combined_text.str.contains(pat, regex=True).to_numpy().astype(int)

        lexical_pts = np.clip(cue_hits * 5.0, 0.0, cfg.lexical_weight)

        extra_nlp = np.zeros(n, dtype=float)
        if "sent_neg" in res.columns:
            extra_nlp += pd.to_numeric(res["sent_neg"], errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy() * 10.0
        if "toxic" in res.columns:
            extra_nlp += pd.to_numeric(res["toxic"], errors="coerce").fillna(0.0).clip(0.0, 1.0).to_numpy() * 15.0

        total_score = np.clip(
            anomaly_pts + reach_pts + fake_pts + opacity_pts + lexical_pts + extra_nlp,
            0.0,
            100.0,
        )
        res["risk_score"] = np.round(total_score, 1)
        res["risk_level"] = pd.Series(res["risk_score"]).apply(self._score_to_level).values

        # Пояснення факторів ризику
        factors_list = []
        low_prob = (~is_noise) & (prob < 0.5)
        large_reach = reach_pts >= 12.0
        has_cues = cue_hits > 0
        for i in range(n):
            reasons = []
            if is_noise[i]:
                reasons.append("Аномалія HDBSCAN (-1)")
            elif low_prob[i]:
                reasons.append("Прикордонний кластер")
            if is_fake[i]:
                reasons.append("Позначка fake")
            if large_reach[i]:
                reasons.append("Велика аудиторія")
            if empty_large[i]:
                reasons.append("Відсутній опис при великій аудиторії")
            if has_bot_invite[i]:
                reasons.append("Бот/інвайт-посилання")
            if has_cues[i]:
                reasons.append("Конфліктні маркери")
            factors_list.append("; ".join(reasons) if reasons else "Базовий рівень")

        res["risk_factors"] = factors_list
        return res

    def get_risk_summary(self, scored_df: pd.DataFrame) -> dict:
        """Зведена статистика розподілу ризиків по каналах."""
        if scored_df.empty or "risk_score" not in scored_df.columns:
            return {
                "total": 0,
                "mean_score": 0.0,
                "max_score": 0.0,
                "critical_count": 0,
                "high_count": 0,
                "medium_count": 0,
                "low_count": 0,
                "high_plus_pct": 0.0,
            }

        levels = scored_df["risk_level"]
        total = len(scored_df)
        critical_count = int((levels == "Critical").sum())
        high_count = int((levels == "High").sum())
        medium_count = int((levels == "Medium").sum())
        low_count = int((levels == "Low").sum())
        return {
            "total": total,
            "mean_score": round(float(scored_df["risk_score"].mean()), 1),
            "max_score": round(float(scored_df["risk_score"].max()), 1),
            "critical_count": critical_count,
            "high_count": high_count,
            "medium_count": medium_count,
            "low_count": low_count,
            "high_plus_pct": round((critical_count + high_count) / total * 100.0, 1),
        }

    # ------------------------------------------------------------------ #
    # Live-перевірка тексту                                              #
    # ------------------------------------------------------------------ #

    def analyze_text(
        self,
        text: str,
        use_transformer: bool = False,
        analyzer=None,
    ) -> dict:
        """
        Оцінити інформаційний ризик та тональність одного повідомлення в реальному часі.
        """
        raw_text = text or ""
        clean_text = self._preprocessor.clean(raw_text) or raw_text.strip()
        lower_text = clean_text.lower()

        neg_hits = [w for w in self._NEGATIVE_TERMS if w in lower_text]
        tox_hits = [w for w in self._TOXIC_TERMS if w in lower_text]
        manip_hits = [w for w in self._MANIPULATION_TERMS if w in lower_text]
        pos_hits = [w for w in self._POSITIVE_TERMS if w in lower_text]

        letters = [ch for ch in raw_text if ch.isalpha()]
        caps_ratio = (sum(1 for ch in letters if ch.isupper()) / len(letters)) if len(letters) >= 8 else 0.0
        has_excess_punct = bool(self._EXCL_QUEST_RE.search(raw_text))
        has_symbols = bool(self._SYMBOL_CUE_RE.search(raw_text))

        # Токсичність оцінюється стилістико-лексично (0..1)
        tox_raw = 0.04 + 0.28 * len(tox_hits) + 0.10 * len(manip_hits) + (0.15 if caps_ratio > 0.35 else 0.0)
        toxicity_est = round(float(np.clip(tox_raw, 0.0, 0.99)), 3)

        if use_transformer:
            if analyzer is None:
                from core.sentiment_analyzer import SentimentAnalyzer
                analyzer = SentimentAnalyzer()
            res_list = analyzer.analyze_batch([clean_text[:512]], show_progress=False)
            sent_res = res_list[0] if res_list else {"label": "neutral", "neg": 0.0, "neu": 1.0, "pos": 0.0}
            neg = float(sent_res.get("neg") or 0.0)
            neu = float(sent_res.get("neu") or 0.0)
            pos = float(sent_res.get("pos") or 0.0)
            total = neg + neu + pos
            if total > 0:
                neg, neu, pos = neg / total, neu / total, pos / total
            else:
                neg, neu, pos = 0.0, 1.0, 0.0
            sentiment = sent_res.get("label") or "neutral"
            engine = "XLM-RoBERTa"
        else:
            # Швидкий мультимовний лексико-стилістичний рушій
            neg_score = 0.15 + 0.25 * len(neg_hits) + 0.30 * len(tox_hits) + 0.18 * len(manip_hits) + (0.12 if caps_ratio > 0.35 else 0.0)
            pos_score = 0.15 + 0.30 * len(pos_hits)
            neu_score = 0.70 if (len(neg_hits) + len(tox_hits) + len(manip_hits) + len(pos_hits) == 0) else 0.30

            arr = np.array([neg_score, neu_score, pos_score], dtype=float)
            arr = arr / arr.sum()
            neg, neu, pos = float(arr[0]), float(arr[1]), float(arr[2])
            idx = int(np.argmax(arr))
            sentiment = ("negative", "neutral", "positive")[idx]
            engine = "Fast Lexicon Engine"

        # Збираємо фактори ризику
        factors: list[str] = []
        if tox_hits:
            factors.append(f"Токсична / ворожа лексика ({', '.join(tox_hits[:3])})")
        if manip_hits:
            factors.append(f"Маніпулятивні тригери терміновості ({', '.join(manip_hits[:3])})")
        if neg_hits:
            factors.append(f"Кризова / конфліктна лексика ({', '.join(neg_hits[:3])})")
        if caps_ratio > 0.35:
            factors.append(f"Агресивний CAPS ({caps_ratio * 100:.0f}% великих літер)")
        if has_excess_punct:
            factors.append("Надмірна емоційна пунктуація (!!! / ???)")
        if has_symbols:
            factors.append("Конфліктні або тривожні символи")
        if neg >= 0.55 and not neg_hits and not tox_hits:
            factors.append("Висока негативна тональність моделі")

        # Підсумковий індекс ризику тексту (0..100)
        risk_val = (
            neg * 35.0
            + toxicity_est * 35.0
            + min(len(manip_hits) * 12.0, 24.0)
            + min(len(neg_hits) * 5.0, 15.0)
            + (8.0 if caps_ratio > 0.35 else 0.0)
            + (5.0 if has_excess_punct else 0.0)
            + (5.0 if has_symbols else 0.0)
            - min(len(pos_hits) * 4.0, 10.0)
        )
        risk_score = round(float(np.clip(risk_val, 0.0, 100.0)), 1)
        risk_level = self._score_to_level(risk_score)

        if not factors:
            factors.append("Інформаційних тригерів ризику не виявлено")

        return {
            "clean_text": clean_text,
            "sentiment": sentiment,
            "neg": round(neg, 3),
            "neu": round(neu, 3),
            "pos": round(pos, 3),
            "toxicity_est": toxicity_est,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_factors": factors,
            "engine": engine,
        }

    def _score_to_level(self, score: float) -> str:
        cfg = self.config
        if score >= cfg.critical_threshold:
            return "Critical"
        if score >= cfg.high_threshold:
            return "High"
        if score >= cfg.medium_threshold:
            return "Medium"
        return "Low"


class SpikeDetector:
    """
    Статистичний детектор аномальних сплесків негативної тональності в часі
    на основі зсунутого ковзного середнього та Z-score.
    """

    def detect_spikes(
        self,
        df: pd.DataFrame,
        date_col: str = "date",
        sentiment_col: str = "sentiment",
        group_col: Optional[str] = "side",
        freq: str = "M",
        window: int = 3,
        z_threshold: float = 1.5,
        min_posts: int = 5,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Виявити часові періоди з аномально високою часткою негативних повідомлень.

        Returns:
            (ts_df, alerts_df)
        """
        if df.empty or date_col not in df.columns or sentiment_col not in df.columns:
            empty = pd.DataFrame(
                columns=["period", "post_count", "neg_count", "neg_pct", "rolling_mean", "z_score", "is_spike", "severity"]
            )
            return empty, empty.copy()

        work = df.copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce", utc=True)
        work = work[work[date_col].notna()].copy()
        if work.empty:
            empty = pd.DataFrame(
                columns=["period", "post_count", "neg_count", "neg_pct", "rolling_mean", "z_score", "is_spike", "severity"]
            )
            return empty, empty.copy()

        work["period"] = work[date_col].dt.tz_localize(None).dt.to_period(freq).astype(str)
        work["_is_neg"] = (work[sentiment_col].astype(str).str.lower() == "negative").astype(int)

        use_group = bool(group_col and group_col in work.columns)
        group_keys = ["period", group_col] if use_group else ["period"]

        ts_df = (
            work.groupby(group_keys, as_index=False)
            .agg(
                post_count=("_is_neg", "size"),
                neg_count=("_is_neg", "sum"),
            )
        )
        ts_df["neg_pct"] = (ts_df["neg_count"] / ts_df["post_count"] * 100.0).round(1)
        ts_df = ts_df.sort_values(group_keys[::-1]).reset_index(drop=True)

        def _compute_group_z(grp: pd.DataFrame) -> pd.DataFrame:
            g = grp.sort_values("period").copy()
            s = g["neg_pct"].astype(float)
            shifted = s.shift(1)
            r_mean = shifted.rolling(window=window, min_periods=1).mean()
            r_std = shifted.rolling(window=window, min_periods=2).std()

            fallback_std = float(s.std()) if len(s) > 1 and pd.notna(s.std()) else 1.0
            fallback_std = max(fallback_std, 1.0)
            std = r_std.fillna(fallback_std).clip(lower=1.0)

            r_mean_filled = r_mean.fillna(float(s.iloc[0]))
            z = ((s - r_mean_filled) / std).fillna(0.0)

            g["rolling_mean"] = r_mean_filled.round(1)
            g["z_score"] = z.round(2)
            return g

        if use_group:
            ts_df = pd.concat(
                [_compute_group_z(grp) for _, grp in ts_df.groupby(group_col, sort=False)],
                ignore_index=True,
            )
        else:
            ts_df = _compute_group_z(ts_df)

        ts_df["is_spike"] = (ts_df["z_score"] >= z_threshold) & (ts_df["post_count"] >= min_posts)
        ts_df["severity"] = np.where(
            ts_df["is_spike"] & (ts_df["z_score"] >= z_threshold + 1.0),
            "Critical Spike",
            np.where(ts_df["is_spike"], "Elevated Spike", "Normal"),
        )

        alerts_df = (
            ts_df[ts_df["is_spike"]]
            .sort_values("z_score", ascending=False)
            .reset_index(drop=True)
        )
        return ts_df, alerts_df
