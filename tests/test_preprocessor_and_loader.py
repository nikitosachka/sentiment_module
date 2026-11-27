from pathlib import Path

import pandas as pd
import pytest

from core.data_loader import DataLoader
from core.preprocessor import TextPreprocessor
from core.segmentor import ChannelSegmentor


def test_text_preprocessor_clean_preserves_emojis_and_strips_noise():
    prep = TextPreprocessor(min_length=5)
    raw = (
        "Forwarded from @news_source\n"
        "<b>Терміново!</b> #Україна переможе 🇺🇦🔥 "
        "Деталі: https://example.com/news @admin"
    )
    cleaned = prep.clean(raw)
    assert cleaned is not None
    assert "https://" not in cleaned
    assert "@news_source" not in cleaned
    assert "@admin" not in cleaned
    assert "<b>" not in cleaned
    assert "Forwarded from" not in cleaned
    assert "Україна" in cleaned
    assert "#" not in cleaned
    assert "🇺🇦🔥" in cleaned


def test_text_preprocessor_filters_short_and_empty_texts():
    prep = TextPreprocessor(min_length=10)
    assert prep.clean("") is None
    assert prep.clean("   ") is None
    assert prep.clean("https://t.me/test") is None
    assert prep.clean("Ок!") is None

    df = pd.DataFrame({
        "text": [
            "Це достатньо довгий текст для перевірки препроцесора.",
            "Коротко",
            None,
        ]
    })
    out = prep.process_dataframe(df)
    assert len(out) == 1
    assert "clean_text" in out.columns


def test_data_loader_sample_date_filter_and_chunks(tmp_path: Path):
    csv_path = tmp_path / "sample_posts.csv"
    df_in = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "channel_id": ["101", "101", "102", "102"],
        "date": ["2022-01-10", "2023-05-10", "2023-06-15", "2024-02-01"],
        "text": ["Перший пост про події", "Другий пост у травні", "", "Четвертий пост у лютому"],
    })
    df_in.to_csv(csv_path, index=False)

    loader = DataLoader()
    sampled = loader.load_sample(
        csv_path,
        sample_size=10,
        date_range=("2023-01-01", "2023-12-31"),
    )
    assert len(sampled) == 1
    assert sampled["id"].iloc[0] == 2

    chunks = list(loader.iter_chunks(csv_path, chunksize=2))
    assert len(chunks) == 2
    assert sum(len(c) for c in chunks) == 4


def test_channel_segmentor_enrich_and_stats():
    segmentor = ChannelSegmentor()
    clusters_df = pd.DataFrame({
        "channel_id": ["100", "200"],
        "cluster": ["UA", "RU"],
        "side": ["pro-Ukrainian", "pro-Russian"],
    })
    segmentor.load_clusters(clusters_df)

    posts_df = pd.DataFrame({
        "channel_id": ["100", "200", "999"],
        "sentiment": ["negative", "neutral", "positive"],
        "sent_neg": [0.85, 0.10, 0.05],
        "sent_neu": [0.10, 0.80, 0.15],
        "sent_pos": [0.05, 0.10, 0.80],
        "sentiment_score": [0.85, 0.80, 0.80],
    })
    enriched = segmentor.enrich_dataframe(posts_df)
    assert enriched.loc[enriched["channel_id"] == "999", "side"].iloc[0] == "unknown"

    stats = segmentor.get_cluster_stats(enriched.dropna(subset=["cluster"]))
    assert len(stats) == 2
    assert set(stats["side"]) == {"pro-Ukrainian", "pro-Russian"}


def test_channel_segmentor_missing_columns_raises():
    segmentor = ChannelSegmentor()
    bad_df = pd.DataFrame({"peer_id": ["100"], "side": ["pro-Ukrainian"]})
    with pytest.raises(ValueError):
        segmentor.load_clusters(bad_df)
