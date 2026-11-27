"""
core/semantic_embedder.py — Семантичні векторні ембедінги каналів + зменшення розмірності UMAP.

Підтримує два бекенди:
    - "tfidf_umap": швидкі символьні n-грами (char_wb 3..5) → TruncatedSVD(32) → UMAP
    - "transformer_umap": мультимовний HuggingFace трансформер + mean pooling + кешування .npy → UMAP
"""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer

logger = logging.getLogger(__name__)


class ChannelSemanticEmbedder:
    """
    Витяг семантичних ознак із назв та описів Telegram-каналів (title + about)
    із подальшим нелінійним стисненням через UMAP для HDBSCAN і 2D-візуалізації.
    """

    _NOISE_RE = re.compile(r"https?://\S+|www\.\S+|@\w+", re.IGNORECASE)
    _WS_RE = re.compile(r"\s+")

    def __init__(
        self,
        backend: str = "tfidf_umap",
        n_components: int = 3,
        model_name: str = "intfloat/multilingual-e5-small",
        cache_dir: str | Path = "data/processed",
        random_state: int = 42,
    ):
        self.backend = backend
        self.n_components = n_components
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.random_state = random_state

    def fit_transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """
        Побудувати семантичні UMAP-ознаки для кластеризації та 2D-проєкцію для візуалізації.

        Returns:
            (sem_feats, umap_2d)
        """
        texts = self._prepare_texts(df)

        if self.backend == "transformer_umap":
            dense = self._encode_transformer(df, texts)
        else:
            dense = self._encode_tfidf_svd(texts)

        n_samples = len(dense)
        n_neighbors = max(5, min(15, n_samples - 1))
        n_comp_cl = max(2, min(self.n_components, n_samples - 2))

        reducer_cl = umap.UMAP(
            n_components=n_comp_cl,
            n_neighbors=n_neighbors,
            min_dist=0.05,
            metric="euclidean",
            random_state=self.random_state,
            n_jobs=1,
            compatibility_layout=False,
        )
        sem_feats = reducer_cl.fit_transform(dense)

        reducer_2d = umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="euclidean",
            random_state=self.random_state,
            n_jobs=1,
            compatibility_layout=False,
        )
        umap_2d = reducer_2d.fit_transform(dense)

        return sem_feats.astype(np.float32), umap_2d.astype(np.float32)

    def _prepare_texts(self, df: pd.DataFrame) -> list[str]:
        title = df["title"].fillna("").astype(str) if "title" in df.columns else pd.Series("", index=df.index)
        about = df["about"].fillna("").astype(str) if "about" in df.columns else pd.Series("", index=df.index)
        combined = (title + " " + about).str.strip()
        cleaned = (
            combined.str.replace(self._NOISE_RE, " ", regex=True)
            .str.replace(self._WS_RE, " ", regex=True)
            .str.strip()
        )
        # Не залишаємо порожніх рядків, щоб уникнути нульових векторів у SVD/UMAP
        return [t if t else "_empty_channel_" for t in cleaned.tolist()]

    def _encode_tfidf_svd(self, texts: list[str]) -> np.ndarray:
        min_df = 5 if len(texts) >= 200 else 1
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=5000,
            min_df=min_df,
            sublinear_tf=True,
        )
        X_tfidf = vec.fit_transform(texts)
        n_comp = max(2, min(32, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1))
        X_svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state).fit_transform(X_tfidf)
        X_norm = Normalizer(norm="l2").fit_transform(X_svd)
        return X_norm.astype(np.float32)

    def _encode_transformer(self, df: pd.DataFrame, texts: list[str]) -> np.ndarray:
        ids = df["id"].astype(str).tolist() if "id" in df.columns else [str(i) for i in range(len(texts))]
        key_hash = hashlib.md5(("|".join(ids)).encode("utf-8")).hexdigest()[:12]
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", self.model_name)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"emb_{slug}_{key_hash}.npy"

        if cache_file.exists():
            cached = np.load(cache_file)
            if len(cached) == len(texts):
                logger.info(f"Завантажено кешовані трансформерні ембедінги: {cache_file}")
                return cached

        import torch
        from transformers import AutoModel, AutoTokenizer

        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        logger.info(f"Обчислення ембедінгів {self.model_name} на {device} для {len(texts):,} каналів...")
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModel.from_pretrained(self.model_name).to(device)
        model.eval()

        prefixed = [f"passage: {t}" for t in texts]
        embs = []
        batch_size = 64
        with torch.no_grad():
            for i in range(0, len(prefixed), batch_size):
                batch = prefixed[i : i + batch_size]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                ).to(device)
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                embs.append(pooled.cpu().numpy())

        dense = np.vstack(embs).astype(np.float32)
        np.save(cache_file, dense)
        logger.info(f"Ембедінги збережено у кеш: {cache_file}")
        return dense
