from pathlib import Path

import pandas as pd

from core.channel_clusterizer import NOISE_CLUSTER_NAME, ChannelClusterizer
from core.cluster_benchmark import ClusteringBenchmark
from core.post_aggregator import POST_FEATURE_COLUMNS, PostBehaviorAggregator


def test_clusterizer_baseline_mode(sample_channels_csv: Path):
    clusterizer = ChannelClusterizer(
        min_cluster_size=15,
        min_samples=5,
        feature_mode="baseline",
    )
    df = clusterizer.fit_predict(sample_channels_csv)
    assert len(df) == 180
    assert {"cluster_own", "cluster_prob", "is_noise", "cluster_name", "pca_x", "pca_y"}.issubset(df.columns)
    assert df["cluster_prob"].between(0.0, 1.0).all()
    assert clusterizer.metrics_["n_clusters"] >= 2


def test_clusterizer_weighted_with_validation(sample_channels_csv: Path, sample_leiden_csv: Path):
    clusterizer = ChannelClusterizer(
        min_cluster_size=15,
        min_samples=5,
        feature_mode="weighted",
    )
    df = clusterizer.fit_predict(sample_channels_csv, validation_path=sample_leiden_csv)
    m = clusterizer.metrics_
    assert m["n_clusters"] >= 2
    assert m["n_matched"] == 120
    assert m["Purity"] >= 0.85
    assert m["ARI"] is not None and m["NMI"] is not None

    profiles = clusterizer.get_cluster_profiles()
    val_report = clusterizer.get_validation_report()
    assert not profiles.empty
    assert not val_report.empty
    if (df["cluster_own"] == -1).any():
        assert NOISE_CLUSTER_NAME in df["cluster_name"].values


def test_clusterizer_semantic_umap(sample_channels_csv: Path, sample_leiden_csv: Path):
    clusterizer = ChannelClusterizer(
        min_cluster_size=15,
        min_samples=5,
        feature_mode="semantic_umap",
        semantic_backend="tfidf_umap",
    )
    df = clusterizer.fit_predict(sample_channels_csv, validation_path=sample_leiden_csv)
    assert "umap_x" in df.columns and "umap_y" in df.columns
    assert df["umap_x"].notna().all()
    assert clusterizer.metrics_["n_clusters"] >= 2


def test_post_aggregator_and_full_posts_mode(
    tmp_path: Path,
    sample_channels_csv: Path,
    sample_leiden_csv: Path,
    sample_posts_csv: Path,
):
    # 1. Fallback when posts and cache do not exist
    fb = ChannelClusterizer(min_cluster_size=15, min_samples=5, feature_mode="full_posts")
    fb.fit_predict(
        sample_channels_csv,
        validation_path=sample_leiden_csv,
        posts_path=tmp_path / "missing_posts.csv",
        post_cache_path=tmp_path / "missing_cache.csv",
    )
    assert fb.metrics_["posts_used"] is False

    # 2. Aggregate synthetic posts & verify cache reload
    cache_path = tmp_path / "channel_post_features.csv"
    agg = PostBehaviorAggregator()
    agg_df = agg.aggregate_posts(sample_posts_csv, cache_path=cache_path, chunksize=50)
    assert len(agg_df) == 120
    assert cache_path.exists()
    for col in POST_FEATURE_COLUMNS:
        assert col in agg_df.columns

    reloaded = agg.load_or_aggregate(posts_path=None, cache_path=cache_path)
    assert reloaded is not None and len(reloaded) == 120

    # 3. Run full_posts mode using aggregated post features
    full = ChannelClusterizer(min_cluster_size=15, min_samples=5, feature_mode="full_posts")
    df_full = full.fit_predict(
        sample_channels_csv,
        validation_path=sample_leiden_csv,
        posts_path=sample_posts_csv,
        post_cache_path=cache_path,
    )
    assert full.metrics_["posts_used"] is True
    assert "v_ukraine_ratio" in df_full.columns


def test_clustering_benchmark_and_ablation(
    tmp_path: Path,
    sample_channels_csv: Path,
    sample_leiden_csv: Path,
    sample_posts_csv: Path,
):
    bm = ClusteringBenchmark()
    results_df, scatter_dfs = bm.run(
        channels_path=sample_channels_csv,
        validation_path=sample_leiden_csv,
        sample_size=180,
        kmeans_k=3,
        dbscan_eps=1.0,
        dbscan_min_samples=5,
        hdbscan_min_cluster_size=15,
        hdbscan_min_samples=5,
        feature_mode="weighted",
    )
    assert list(results_df["Algorithm"]) == ["HDBSCAN", "K-Means", "DBSCAN"]
    assert set(scatter_dfs.keys()) == {"HDBSCAN", "K-Means", "DBSCAN"}
    assert results_df["Purity"].notna().all()

    cache_path = tmp_path / "ablation_post_cache.csv"
    ab_df = bm.run_ablation(
        channels_path=sample_channels_csv,
        validation_path=sample_leiden_csv,
        posts_path=sample_posts_csv,
        post_cache_path=cache_path,
        sample_size=180,
        min_cluster_size=15,
        min_samples=5,
    )
    assert list(ab_df["Mode"]) == ["baseline", "weighted", "semantic_umap", "full_posts"]
    assert bool(ab_df.loc[ab_df["Mode"] == "full_posts", "Posts_Used"].iloc[0]) is True
