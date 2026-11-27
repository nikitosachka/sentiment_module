import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from core.post_aggregator import (
    POST_FEATURE_COLUMNS,
    POST_FEATURE_DEFAULTS,
    PostBehaviorAggregator,
)
from core.semantic_embedder import ChannelSemanticEmbedder

logger = logging.getLogger(__name__)

# Повний набір метаданих ознак із channels.csv (використовується для профілювання та baseline)
FEATURE_COLUMNS = [
    "cyrillic_ratio",     # частка кирилиці серед літер у назві та описі [0..1]
    "uk_ratio",           # частка унікально українських літер (і, ї, є, ґ)
    "ru_ratio",           # частка унікально російських літер (ы, э, ё, ъ)
    "log_participants",   # log1p(кількість підписників)
    "log_about_len",      # log1p(довжина опису каналу)
    "channel_age_years",  # вік каналу в роках від дати створення
]

# Ядро зважених ознак без шумових факторів (log_about_len, channel_age_years)
WEIGHTED_FEATURES = [
    "cyrillic_ratio",
    "uk_ratio",
    "ru_ratio",
    "log_participants",
]

NOISE_CLUSTER_NAME = "Аномалії / Шум (-1)"

# Маппінг зовнішніх Leiden-міток у числа (використовується лише для валідації)
SIDE_TO_INT = {
    "pro-Ukrainian": 0,
    "pro-Russian":   1,
    "Neutral":       2,
    "neutral":       2,
}


class ChannelClusterizer:
    """
    Багаторівневий pipeline щільнісної сегментації Telegram-каналів (channels.csv):
        - "baseline":      6 рівновагових ознак із channels.csv
        - "weighted":      4 мовно-масштабні ознаки зі зниженою вагою log_participants
        - "semantic_umap": weighted + семантичні ембедінги (title+about) через UMAP
        - "full_posts":    semantic_umap + агреговані поведінкові ознаки з масиву постів
    """

    def __init__(
        self,
        min_cluster_size: int = 150,
        min_samples: Optional[int] = 15,
        cluster_selection_method: str = "eom",
        sample_size: Optional[int] = None,
        feature_mode: str = "weighted",
        participants_weight: float = 0.25,
        semantic_backend: str = "tfidf_umap",
        umap_components: int = 3,
        random_state: int = 42,
    ):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.cluster_selection_method = cluster_selection_method
        self.sample_size = sample_size
        self.feature_mode = feature_mode
        self.participants_weight = participants_weight
        self.semantic_backend = semantic_backend
        self.umap_components = umap_components
        self.random_state = random_state

        self.df_: Optional[pd.DataFrame] = None
        self.metrics_: dict = {}
        self._posts_used: bool = False

        self._hdbscan = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            cluster_selection_method=cluster_selection_method,
            copy=True,
            n_jobs=-1,
        )
        self._pca = PCA(n_components=2, random_state=random_state)

    # ------------------------------------------------------------------ #
    # Публічний API                                                        #
    # ------------------------------------------------------------------ #

    def fit_predict(
        self,
        channels_path: str | Path,
        validation_path: Optional[str | Path] = None,
        posts_path: Optional[str | Path] = None,
        post_cache_path: str | Path = "data/processed/channel_post_features.csv",
    ) -> pd.DataFrame:
        """
        Сегментувати канали з channels.csv за допомогою HDBSCAN у вибраному режимі ознак.
        """
        df = self._load_and_extract(channels_path)
        df, X_scaled = self._build_feature_matrix(
            df,
            posts_path=posts_path,
            post_cache_path=post_cache_path,
        )

        logger.info(
            f"HDBSCAN ({self.feature_mode}) на {len(df):,} каналах | "
            f"dim={X_scaled.shape[1]}, min_cluster_size={self.min_cluster_size}, "
            f"min_samples={self.min_samples}..."
        )
        labels = self._hdbscan.fit_predict(X_scaled)
        df["cluster_own"] = labels
        df["cluster_prob"] = np.round(self._hdbscan.probabilities_, 3)
        df["is_noise"] = labels == -1

        coords = self._pca.fit_transform(X_scaled)
        df["pca_x"] = coords[:, 0]
        df["pca_y"] = coords[:, 1]

        df = self._name_clusters(df)

        if validation_path and Path(validation_path).exists():
            df = self._attach_external_labels(df, validation_path)

        self.metrics_ = self._validate(df, X_scaled)
        self.metrics_["feature_mode"] = self.feature_mode
        self.metrics_["posts_used"] = self._posts_used
        self._log_metrics()

        self.df_ = df
        logger.info("Кластеризацію завершено ✓")
        return df

    def get_cluster_profiles(self) -> pd.DataFrame:
        """
        Середні значення ознак, кількість каналів і медіана підписників по кластерах.
        """
        if self.df_ is None:
            raise RuntimeError("Спочатку викличте fit_predict()")

        cols = [c for c in FEATURE_COLUMNS + POST_FEATURE_COLUMNS if c in self.df_.columns]
        agg_spec: dict = {col: (col, "mean") for col in cols}
        agg_spec["count"] = ("cluster_own", "size")
        if "participants_count" in self.df_.columns:
            agg_spec["median_participants"] = ("participants_count", "median")

        profile = (
            self.df_.groupby(["cluster_own", "cluster_name"], as_index=False)
            .agg(**agg_spec)
        )
        for col in cols:
            profile[col] = profile[col].round(3)
        if "median_participants" in profile.columns:
            profile["median_participants"] = profile["median_participants"].round(0)
        return profile

    def get_validation_report(self) -> pd.DataFrame:
        """
        Таблиця зовнішньої валідації: кластери HDBSCAN vs еталонні мітки Leiden на перетині.
        """
        if self.df_ is None:
            raise RuntimeError("Спочатку викличте fit_predict()")
        if "leiden_side" not in self.df_.columns:
            return pd.DataFrame()

        matched = self.df_[self.df_["leiden_side"].notna()]
        if matched.empty:
            return pd.DataFrame()

        report = (
            matched.groupby(["cluster_name", "leiden_side"])
            .size()
            .reset_index(name="count")
        )
        report["pct"] = (
            report.groupby("cluster_name")["count"]
            .transform(lambda x: (x / x.sum() * 100).round(1))
        )
        return report.sort_values(["cluster_name", "count"], ascending=[True, False])

    # ------------------------------------------------------------------ #
    # Приватні методи                                                      #
    # ------------------------------------------------------------------ #

    def _load_and_extract(self, channels_path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(channels_path, low_memory=False)
        logger.info(f"Завантажено channels.csv: {len(df):,} записів")

        if self.sample_size is not None and 0 < self.sample_size < len(df):
            df = df.sample(n=self.sample_size, random_state=self.random_state).reset_index(drop=True)
            logger.info(f"Відібрано вибірку: {len(df):,} каналів")

        title = df["title"].fillna("").astype(str) if "title" in df.columns else pd.Series("", index=df.index)
        about = df["about"].fillna("").astype(str) if "about" in df.columns else pd.Series("", index=df.index)
        full = (title + " " + about).str.strip()

        cyr = full.str.count(r"[а-яА-ЯёЁіїєґІЇЄҐ]")
        lat = full.str.count(r"[a-zA-Z]")
        alpha = (cyr + lat).clip(lower=1)
        uk_ch = full.str.count(r"[іїєґІЇЄҐ]")
        ru_ch = full.str.count(r"[ыэёъЫЭЁЪ]")
        spec = (uk_ch + ru_ch).clip(lower=1)

        df["cyrillic_ratio"] = (cyr / alpha).round(4)
        df["uk_ratio"] = (uk_ch / spec).round(4)
        df["ru_ratio"] = (ru_ch / spec).round(4)

        participants = (
            pd.to_numeric(df["participants_count"], errors="coerce")
            if "participants_count" in df.columns
            else pd.Series(np.nan, index=df.index)
        )
        part_median = float(participants.median()) if participants.notna().any() else 0.0
        df["log_participants"] = np.log1p(participants.fillna(part_median).clip(lower=0))
        df["log_about_len"] = np.log1p(about.str.len())

        dt = (
            pd.to_datetime(df["date"], errors="coerce", utc=True)
            if "date" in df.columns
            else pd.Series(pd.NaT, index=df.index)
        )
        ref_date = dt.max() if dt.notna().any() else pd.Timestamp("2025-01-01", tz="UTC")
        age_years = ((ref_date - dt).dt.days / 365.25).clip(lower=0)
        age_median = float(age_years.median()) if age_years.notna().any() else 0.0
        df["channel_age_years"] = age_years.fillna(age_median)

        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(0.0)
        return df

    def _build_feature_matrix(
        self,
        df: pd.DataFrame,
        posts_path: Optional[str | Path] = None,
        post_cache_path: str | Path = "data/processed/channel_post_features.csv",
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Сформувати стандартизовану матрицю ознак відповідно до feature_mode."""
        self._posts_used = False
        work = df.copy()

        if self.feature_mode == "baseline":
            X_scaled = StandardScaler().fit_transform(work[FEATURE_COLUMNS].values)
            return work, X_scaled

        # Варіант 1: зважені мовно-масштабні ознаки
        X_base = StandardScaler().fit_transform(work[WEIGHTED_FEATURES].values)
        X_base[:, 3] *= float(self.participants_weight)

        if self.feature_mode == "weighted":
            return work, X_base

        # Варіант 2: + семантичні ембедінги (title + about) через UMAP
        embedder = ChannelSemanticEmbedder(
            backend=self.semantic_backend,
            n_components=self.umap_components,
            random_state=self.random_state,
        )
        sem_feats, umap_2d = embedder.fit_transform(work)
        work["umap_x"] = umap_2d[:, 0]
        work["umap_y"] = umap_2d[:, 1]
        X_sem = StandardScaler().fit_transform(sem_feats) * 0.25
        X_scaled = np.hstack([X_base, X_sem])

        if self.feature_mode == "semantic_umap":
            return work, X_scaled

        # Варіант 3: + поведінкові ознаки постів (якщо файл або кеш доступні)
        if self.feature_mode == "full_posts":
            post_df = PostBehaviorAggregator().load_or_aggregate(
                posts_path=posts_path,
                cache_path=post_cache_path,
            )
            if post_df is not None and not post_df.empty:
                post_df = post_df.copy()
                post_df["_join_id"] = post_df["peer_id"].astype(str).str.strip()
                post_df = post_df.drop_duplicates(subset=["_join_id"])
                merge_cols = ["_join_id"] + [c for c in POST_FEATURE_COLUMNS if c in post_df.columns]

                work["_join_id"] = work["id"].astype(str).str.strip()
                work = work.merge(post_df[merge_cols], on="_join_id", how="left")
                work = work.drop(columns=["_join_id"])

                # Заповнення пропусків для каналів, які не увійшли до файлу постів
                if "post_uk_ratio" in work.columns:
                    work["post_uk_ratio"] = work["post_uk_ratio"].fillna(work["uk_ratio"])
                if "post_ru_ratio" in work.columns:
                    work["post_ru_ratio"] = work["post_ru_ratio"].fillna(work["ru_ratio"])
                for col, default_val in POST_FEATURE_DEFAULTS.items():
                    if col in work.columns:
                        work[col] = work[col].fillna(default_val)

                avail_post_cols = [c for c in POST_FEATURE_COLUMNS if c in work.columns]
                if avail_post_cols:
                    X_post = StandardScaler().fit_transform(work[avail_post_cols].values) * 0.6
                    X_scaled = np.hstack([X_scaled, X_post])
                    self._posts_used = True

        return work, X_scaled

    def _name_clusters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Автоматично назвати кластери за їхніми середніми мовно-структурними ознаками."""
        name_map: dict[int, str] = {}
        used_counts: dict[str, int] = {}

        for cluster_id in sorted(df["cluster_own"].unique()):
            if cluster_id == -1:
                name_map[cluster_id] = NOISE_CLUSTER_NAME
                continue

            sub = df[df["cluster_own"] == cluster_id]
            uk_m = float(sub["uk_ratio"].mean())
            ru_m = float(sub["ru_ratio"].mean())
            cyr_m = float(sub["cyrillic_ratio"].mean())

            if uk_m >= 0.6:
                lang_label = "Україномовні"
            elif ru_m >= 0.6:
                lang_label = "Російськомовні"
            elif cyr_m < 0.3:
                lang_label = "Іншомовні / Латиниця"
            else:
                lang_label = "Кириличні (нейтральні)"

            if self.feature_mode == "baseline":
                about_m = float(sub["log_about_len"].mean())
                suffix = "(з описом)" if about_m >= 1.5 else "(без опису)"
            else:
                med_part = (
                    float(sub["participants_count"].median())
                    if "participants_count" in sub.columns and sub["participants_count"].notna().any()
                    else 0.0
                )
                if med_part >= 10_000:
                    suffix = "(великі)"
                elif med_part >= 1_500:
                    suffix = "(середні)"
                else:
                    suffix = "(малі)"

            base_name = f"{lang_label} {suffix}"
            used_counts[base_name] = used_counts.get(base_name, 0) + 1
            if used_counts[base_name] > 1:
                name_map[cluster_id] = f"{base_name} #{used_counts[base_name]}"
            else:
                name_map[cluster_id] = base_name

        df["cluster_name"] = df["cluster_own"].map(name_map)
        return df

    def _attach_external_labels(
        self, df: pd.DataFrame, validation_path: str | Path
    ) -> pd.DataFrame:
        """Приєднати еталонні мітки з leiden_clusters.csv за ключем id == peer_id для оцінки."""
        header = pd.read_csv(validation_path, nrows=0)
        val_cols = [c for c in ("peer_id", "side", "cluster") if c in header.columns]
        if "peer_id" not in val_cols or "side" not in val_cols:
            logger.warning(f"У {validation_path} відсутні колонки peer_id/side — валідацію пропущено")
            return df

        val_df = pd.read_csv(validation_path, usecols=val_cols)
        val_df["_join_id"] = val_df["peer_id"].astype(str).str.strip()
        val_df = val_df.drop_duplicates(subset=["_join_id"])
        rename_map = {"side": "leiden_side"}
        if "cluster" in val_df.columns:
            rename_map["cluster"] = "leiden_cluster"
        val_df = val_df.rename(columns=rename_map)

        keep_cols = ["_join_id", "leiden_side"] + (
            ["leiden_cluster"] if "leiden_cluster" in val_df.columns else []
        )

        res = df.copy()
        res["_join_id"] = res["id"].astype(str).str.strip()
        res = res.merge(val_df[keep_cols], on="_join_id", how="left")
        res = res.drop(columns=["_join_id"])
        return res

    def _validate(self, df: pd.DataFrame, X_scaled: np.ndarray) -> dict:
        """Розрахувати внутрішні та (за наявності перетину з Leiden) зовнішні метрики."""
        y_pred = df["cluster_own"].to_numpy()
        n_clusters = len(set(y_pred) - {-1})
        n_noise = int((y_pred == -1).sum())
        noise_pct = round(n_noise / len(df) * 100, 1) if len(df) else 0.0

        mask_non_noise = y_pred != -1
        n_non_noise = int(mask_non_noise.sum())
        silhouette = (
            round(
                float(
                    silhouette_score(
                        X_scaled[mask_non_noise],
                        y_pred[mask_non_noise],
                        sample_size=min(3000, n_non_noise),
                        random_state=self.random_state,
                    )
                ),
                4,
            )
            if n_clusters >= 2 and n_non_noise > n_clusters
            else None
        )

        metrics: dict = {
            "n_channels": len(df),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_pct": noise_pct,
            "Silhouette": silhouette,
            "n_matched": 0,
        }

        if "leiden_side" in df.columns:
            y_true = df["leiden_side"].map(SIDE_TO_INT).fillna(-1).astype(int).to_numpy()
            mask_all = y_true >= 0
            mask_cl = mask_all & mask_non_noise

            if mask_all.sum() > 0:
                metrics["n_matched"] = int(mask_all.sum())
                metrics["n_matched_clustered"] = int(mask_cl.sum())
                metrics["ARI_all"] = round(
                    float(adjusted_rand_score(y_true[mask_all], y_pred[mask_all])), 4
                )
                if mask_cl.sum() > 0:
                    y_t_cl = y_true[mask_cl]
                    y_p_cl = y_pred[mask_cl]
                    metrics["ARI"] = round(float(adjusted_rand_score(y_t_cl, y_p_cl)), 4)
                    metrics["NMI"] = round(float(normalized_mutual_info_score(y_t_cl, y_p_cl)), 4)

                    cl_series = pd.Series(y_p_cl)
                    t_series = pd.Series(y_t_cl)
                    dom_map = (
                        pd.DataFrame({"c": cl_series, "t": t_series})
                        .groupby("c")["t"]
                        .agg(lambda s: s.value_counts().idxmax())
                        .to_dict()
                    )
                    metrics["Purity"] = round(float((cl_series.map(dom_map) == t_series).mean()), 4)
                else:
                    metrics["ARI"] = 0.0
                    metrics["NMI"] = 0.0
                    metrics["Purity"] = 0.0

        return metrics

    def _log_metrics(self):
        """Вивести метрики у лог."""
        m = self.metrics_
        logger.info("─" * 40)
        logger.info(f"РЕЗУЛЬТАТИ СЕГМЕНТАЦІЇ (HDBSCAN | mode={m.get('feature_mode')}):")
        logger.info(f"  Каналів: {m['n_channels']:,} | Кластерів: {m['n_clusters']} | Шум (-1): {m['n_noise']:,} ({m['noise_pct']}%)")
        logger.info(f"  Silhouette Score (без шуму): {m['Silhouette']}")
        if m.get("n_matched", 0) > 0:
            logger.info(
                f"  Зовнішня валідація (перетин з Leiden = {m['n_matched']:,}): "
                f"ARI={m.get('ARI')}, NMI={m.get('NMI')}, Purity={m.get('Purity')}"
            )
        logger.info("─" * 40)
