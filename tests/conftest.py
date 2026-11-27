import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture
def sample_channels_csv(tmp_path: Path) -> Path:
    """Create a synthetic 180-channel dataset matching channels.csv schema."""
    rng = np.random.default_rng(42)
    rows = []
    cid_base = 1_000_000_000

    # 60 Ukrainian channels (with і, ї, є, ґ)
    for i in range(60):
        rows.append({
            "id": cid_base + i,
            "title": f"Українські Новини Києва №{i}",
            "date": f"2021-{(i % 12) + 1:02d}-15 10:00:00",
            "fake": False,
            "username": f"ua_news_{i}",
            "about": f"Офіційний інформаційний канал про події в Україні та Києві, випуск {i}.",
            "pts": np.nan,
            "participants_count": int(rng.integers(2_000, 120_000)),
            "pinned_msg_id": np.nan,
            "linked_chat_id": np.nan,
        })

    # 60 Russian channels (with ы, э, ё, ъ)
    for i in range(60):
        idx = 60 + i
        rows.append({
            "id": cid_base + idx,
            "title": f"Новости Российской Федерации №{i}",
            "date": f"2020-{(i % 12) + 1:02d}-10 12:00:00",
            "fake": False,
            "username": f"ru_news_{i}",
            "about": f"События в России и мире, экстренные сводки, аналитика и факты, номер {i}.",
            "pts": np.nan,
            "participants_count": int(rng.integers(2_000, 120_000)),
            "pinned_msg_id": np.nan,
            "linked_chat_id": np.nan,
        })

    # 40 English/Latin channels
    for i in range(40):
        idx = 120 + i
        rows.append({
            "id": cid_base + idx,
            "title": f"Global Tech Digest {i}",
            "date": f"2022-{(i % 12) + 1:02d}-05 08:00:00",
            "fake": False,
            "username": f"tech_global_{i}",
            "about": f"Daily technology updates, software engineering, and open source insights #{i}.",
            "pts": np.nan,
            "participants_count": int(rng.integers(1_000, 40_000)),
            "pinned_msg_id": np.nan,
            "linked_chat_id": np.nan,
        })

    # 20 mixed/noisy channels (including 3 fake=True and empty-about large channels)
    for i in range(20):
        idx = 160 + i
        is_fake = i < 3
        empty_about = i < 6
        rows.append({
            "id": cid_base + idx,
            "title": f"СРОЧНО ФРОНТ 18+ №{i}" if i % 2 == 0 else f"Channel Mix {i}",
            "date": "2018-04-01 09:00:00",
            "fake": is_fake,
            "username": f"mix_ch_{i}",
            "about": "" if empty_about else "Бот @helper_bot https://t.me/+invite123",
            "pts": np.nan,
            "participants_count": int(rng.integers(50_000, 900_000)) if is_fake or empty_about else 500,
            "pinned_msg_id": np.nan,
            "linked_chat_id": np.nan,
        })

    path = tmp_path / "channels.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def sample_leiden_csv(tmp_path: Path, sample_channels_csv: Path) -> Path:
    """Create external Leiden validation labels matching the 120 UA/RU channels."""
    ch = pd.read_csv(sample_channels_csv)
    rows = []
    for _, row in ch.iloc[:60].iterrows():
        rows.append({
            "peer_id": row["id"],
            "side": "pro-Ukrainian",
            "cluster": "Pro-Ukrainian Channels",
        })
    for _, row in ch.iloc[60:120].iterrows():
        rows.append({
            "peer_id": row["id"],
            "side": "pro-Russian",
            "cluster": "Pro-Russian official Z Channels",
        })

    path = tmp_path / "leiden_clusters.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def sample_posts_csv(tmp_path: Path, sample_channels_csv: Path) -> Path:
    """Create 240 synthetic posts across the 120 UA/RU channels."""
    ch = pd.read_csv(sample_channels_csv)
    rows = []
    post_id = 1
    for idx, row in ch.iloc[:120].iterrows():
        cid = row["id"]
        if idx < 60:
            msgs = [
                "В Україні триває війна, волонтери допомогли громаді Києва.",
                "Повідомляємо про відновлення енергопостачання в Україні сьогодні.",
            ]
        else:
            msgs = [
                "На Украине продолжается СВО, экстренные новости дня.",
                "В ситуации на Украине этот укроп и нацист снова в сводках СВО.",
            ]
        for m_idx, msg in enumerate(msgs):
            rows.append({
                "id": post_id,
                "peer_id": cid,
                "date": f"2023-0{(m_idx % 9) + 1}-15 12:00:00",
                "message": msg,
            })
            post_id += 1

    path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
