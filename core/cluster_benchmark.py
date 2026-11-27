"""
core/cluster_benchmark.py — Порівняльний бенчмарк HDBSCAN vs K-Means vs DBSCAN
та Ablation Study для еволюції простору ознак.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from core.channel_clusterizer import SIDE_TO_INT, ChannelClusterizer

logger = logging.getLogger(__name__)


class ClusteringBenchmark:
    """
    Порівняння алгоритмів сегментації Telegram-каналів (HDBSCAN vs K-Means vs DBSCAN)
    та оцінка впливу інженерії ознак (Ablation Study).
    """

    def run(
        self,
        channels_path: str | Path,
        validation_path: Optional[str | Path] = None,
        sample_size: Optional[int] = 10_000,
        kmeans_k: int = 8,
        dbscan_eps: float = 0.7,
        dbscan_min_samples: int = 15,
        hdbscan_min_cluster_size: int = 150,
        hdbscan_min_samples: int = 15,
        feature_mode: str = "weighted",
        participants_weight: float = 0.25,
        semantic_backend: str = "tfidf_umap",
        posts_path: Optional[str | Path] = None,
        post_cache_path: str | Path = "data/processed/channel_post_features.csv",
        random_state: int = 42,
    ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """
        Виконати бенчмарк трьох алгоритмів на одному наборі даних і режимі ознак.
        """
        helper = ChannelClusterizer(
            sample_size=sample_size,
            feature_mode=feature_mode,
            participants_weight=participants_weight,
            semantic_backend=semantic_backend,
            random_state=random_state,
        )
        df = helper._load_and_extract(channels_path)
        df, X_scaled = helper._build_feature_matrix(
            df,
            posts_path=posts_path,
            post_cache_path=post_cache_path,
        )

        if validation_path and Path(validation_path).exists():
            df = helper._attach_external_labels(df, validation_path)

        pca_coords = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled)
        n_rows = len(df)
        plot_idx = (
            np.random.default_rng(random_state).choice(n_rows, size=min(4000, n_rows), replace=False)
            if n_rows > 4000
            else np.arange(n_rows)
        )
        titles_arr = (
            df["title"].fillna("").astype(str).to_numpy()
            if "title" in df.columns
            else np.array([""] * n_rows)
        )

        y_true = None
        mask_leiden = None
        if "leiden_side" in df.columns:
            y_true_arr = df["leiden_side"].map(SIDE_TO_INT).fillna(-1).astype(int).to_numpy()
            if (y_true_arr >= 0).sum() > 0:
                y_true = y_true_arr
                mask_leiden = y_true_arr >= 0

        algorithms = [
            (
                "HDBSCAN",
                HDBSCAN(
                    min_cluster_size=hdbscan_min_cluster_size,
                    min_samples=hdbscan_min_samples,
                    copy=True,
                    n_jobs=-1,
                ),
            ),
            (
                "K-Means",
                KMeans(
                    n_clusters=kmeans_k,
                    random_state=random_state,
                    n_init=10,
                ),
            ),
            (
                "DBSCAN",
                DBSCAN(
                    eps=dbscan_eps,
                    min_samples=dbscan_min_samples,
                    n_jobs=-1,
                ),
            ),
        ]

        rows = []
        scatter_dfs: dict[str, pd.DataFrame] = {}

        for name, model in algorithms:
            t0 = time.perf_counter()
            labels = model.fit_predict(X_scaled)
            elapsed = round(time.perf_counter() - t0, 3)

            n_clusters = len(set(labels) - {-1})
            n_noise = int((labels == -1).sum())
            noise_pct = round(n_noise / n_rows * 100.0, 1) if n_rows else 0.0

            mask_cl = labels != -1
            n_cl_pts = int(mask_cl.sum())

            if n_clusters >= 2 and n_cl_pts > n_clusters:
                sil = round(
                    float(
                        silhouette_score(
                            X_scaled[mask_cl],
                            labels[mask_cl],
                            sample_size=min(3000, n_cl_pts),
                            random_state=random_state,
                        )
                    ),
                    4,
                )
                dbi = round(float(davies_bouldin_score(X_scaled[mask_cl], labels[mask_cl])), 4)
                chs = round(float(calinski_harabasz_score(X_scaled[mask_cl], labels[mask_cl])), 1)
            else:
                sil, dbi, chs = None, None, None

            row = {
                "Algorithm": name,
                "Clusters": n_clusters,
                "Noise": n_noise,
                "Noise_%": noise_pct,
                "Silhouette": sil,
                "Davies_Bouldin": dbi,
                "Calinski_Harabasz": chs,
                "Time_sec": elapsed,
            }

            if y_true is not None and mask_leiden is not None:
                mc = mask_leiden & mask_cl
                if mc.sum() > 0:
                    yt = y_true[mc]
                    yp = labels[mc]
                    row["ARI"] = round(float(adjusted_rand_score(yt, yp)), 4)
                    row["NMI"] = round(float(normalized_mutual_info_score(yt, yp)), 4)
                    dom_map = (
                        pd.DataFrame({"c": yp, "t": yt})
                        .groupby("c")["t"]
                        .agg(lambda s: s.value_counts().idxmax())
                        .to_dict()
                    )
                    row["Purity"] = round(float((pd.Series(yp).map(dom_map) == pd.Series(yt)).mean()), 4)
                else:
                    row["ARI"], row["NMI"], row["Purity"] = None, None, None

            rows.append(row)

            sub_labels = labels[plot_idx]
            scatter_dfs[name] = pd.DataFrame({
                "pca_x": pca_coords[plot_idx, 0],
                "pca_y": pca_coords[plot_idx, 1],
                "cluster_label": ["Шум (-1)" if c == -1 else f"Кластер {c}" for c in sub_labels],
                "title": titles_arr[plot_idx],
            })

        results_df = pd.DataFrame(rows)
        logger.info("Бенчмарк кластеризації (%s) завершено:\n%s", feature_mode, results_df.to_string(index=False))
        return results_df, scatter_dfs

    def run_ablation(
        self,
        channels_path: str | Path,
        validation_path: Optional[str | Path] = None,
        posts_path: Optional[str | Path] = None,
        post_cache_path: str | Path = "data/processed/channel_post_features.csv",
        sample_size: Optional[int] = 10_000,
        min_cluster_size: int = 150,
        min_samples: int = 15,
        participants_weight: float = 0.25,
        semantic_backend: str = "tfidf_umap",
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Ablation Study: порівняння якості HDBSCAN при поступовому додаванні шарів ознак.
        """
        modes = ["baseline", "weighted", "semantic_umap"]
        has_posts = bool(
            (posts_path and Path(posts_path).exists())
            or Path(post_cache_path).exists()
        )
        if has_posts:
            modes.append("full_posts")

        rows = []
        for mode in modes:
            t0 = time.perf_counter()
            clusterizer = ChannelClusterizer(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                sample_size=sample_size,
                feature_mode=mode,
                participants_weight=participants_weight,
                semantic_backend=semantic_backend,
                random_state=random_state,
            )
            clusterizer.fit_predict(
                channels_path,
                validation_path=validation_path,
                posts_path=posts_path,
                post_cache_path=post_cache_path,
            )
            elapsed = round(time.perf_counter() - t0, 3)
            m = clusterizer.metrics_
            rows.append({
                "Mode": mode,
                "Clusters": m.get("n_clusters"),
                "Noise": m.get("n_noise"),
                "Noise_%": m.get("noise_pct"),
                "Silhouette": m.get("Silhouette"),
                "ARI": m.get("ARI"),
                "NMI": m.get("NMI"),
                "Purity": m.get("Purity"),
                "Time_sec": elapsed,
                "Posts_Used": m.get("posts_used", False),
            })

        return pd.DataFrame(rows)
