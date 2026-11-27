# Intelligent Software System for Monitoring and Analyzing Information Risks in Social Networks

A modular Python & Streamlit analytical system designed for density-based Telegram channel segmentation (**HDBSCAN**), multilingual sentiment analysis (**XLM-RoBERTa**), integral information risk scoring, time-series spike detection, and clustering benchmarking.

Developed as part of a Master's thesis at the **Department of Software Systems and Technologies, Faculty of Information Technologies, Taras Shevchenko National University of Kyiv**.

---

## Key Features

- **Multi-View Density-Based Segmentation (`HDBSCAN`):** Segments raw, unlabeled Telegram channels (`channels.csv`) without requiring a predefined cluster count $k$ and automatically isolates borderline/anomalous channels (`-1`). Supports four feature modes:
  1. `baseline` — 6 equal-weight linguistic & metadata features extracted from `title`, `about`, `participants_count`, and `date`.
  2. `weighted` *(default)* — curated linguistic & reach features with tuned audience scaling (`participants_weight = 0.25`).
  3. `semantic_umap` — combines weighted metadata with text embeddings (`TF-IDF + SVD` or multilingual HuggingFace Transformer) compressed via **UMAP** (`umap-learn`), plus 2D UMAP visualization.
  4. `full_posts` — adds chunked behavioral post features (`v_ukraine_ratio`, `war_vs_svo_ratio`, `post_toxic_rate`, language ratios) aggregated from post corpora with disk caching.
- **Multilingual NLP Sentiment Pipeline:** Cleans Telegram messages (removing URLs, HTML, mentions, and forward headers while preserving emojis and punctuation) and evaluates sentiment (`positive` / `neutral` / `negative`) using `cardiffnlp/twitter-xlm-roberta-base-sentiment` with lazy model loading and batch inference.
- **Large-Scale Streaming Data Loader:** Supports multi-gigabyte CSV corpora (79M+ posts) under constrained RAM using **Vitter's Algorithm R (Reservoir Sampling)** and column-selective loading.
- **Information Risk Engine (`RiskScorer` & `SpikeDetector`):**
  - Computes an integral **Channel Risk Score (`0–100`)** (`Low` / `Medium` / `High` / `Critical`) with human-readable risk factor explanations based on HDBSCAN anomaly status, audience reach, `fake` flags, structural opacity, and conflict cues.
  - Detects abnormal negative-sentiment surges over time via shifted rolling **Z-score** (`Elevated Spike` / `Critical Spike`).
  - Provides a **Live Text Risk Checker** (instant multilingual lexicon engine + optional `XLM-RoBERTa` mode).
- **Clustering Benchmark & Ablation Study:** Compares **HDBSCAN vs K-Means vs DBSCAN** on the same standardized feature matrix with internal (`Silhouette`, `Davies-Bouldin`, `Calinski-Harabasz`) and external validation metrics (`ARI`, `NMI`, `Purity`), alongside a feature-engineering ablation study and CSV export.

---

## Project Structure

```text
sentiment_module/
├── config.py                       # Centralized dataclasses configuration
├── pipeline.py                     # CLI Facade orchestrator
├── core/
│   ├── data_loader.py              # Streaming CSV loader & Reservoir Sampling
│   ├── preprocessor.py             # Telegram text cleaning (emoji-preserving)
│   ├── channel_clusterizer.py      # Multi-view HDBSCAN channel segmentation
│   ├── semantic_embedder.py        # TF-IDF / Transformer embeddings + UMAP
│   ├── post_aggregator.py          # Chunked per-channel post behavior aggregator
│   ├── sentiment_analyzer.py       # Batch XLM-RoBERTa sentiment inference
│   ├── segmentor.py                # Cluster/side enrichment & statistics
│   ├── risk_scorer.py              # RiskScorer, SpikeDetector & Live analyzer
│   └── cluster_benchmark.py        # HDBSCAN vs K-Means vs DBSCAN + Ablation
├── dashboard/
│   ├── main.py                     # Streamlit entry point & navigation
│   ├── segmentation_page.py        # HDBSCAN segmentation, UMAP/PCA & Radar UI
│   ├── sentiment_page.py           # Sentiment distribution & temporal dynamics
│   ├── risk_page.py                # Channel Risk Index, Spike Detector & Live UI
│   └── benchmark_page.py           # Algorithm comparison & Ablation Study UI
└── data/
    ├── raw/                        # Local datasets (gitignored)
    └── processed/                  # Cached embeddings & aggregated features (gitignored)
```

---

## Dataset

This project uses the open-access **Russian and Ukrainian War-related Telegram Channels Dataset** hosted on Zenodo:

- **DOI:** `10.5281/zenodo.16949193`
- **Scale:** 66,260 Telegram channels (`channels.csv`), 79,572,856 posts (`post_texts_part_*.csv`), and 3,074 Leiden-labeled channels (`leiden_clusters.csv`).

Because raw datasets exceed GitHub file limits, download them from Zenodo and place them into `data/raw/`:
- `data/raw/channels.csv` — primary unlabeled input for HDBSCAN segmentation.
- `data/raw/leiden_clusters.csv` — optional external benchmark used strictly for post-hoc validation (`ARI`, `NMI`, `Purity`).
- `data/raw/post_texts_part_1.csv` — optional post corpus for sentiment analysis and `full_posts` behavioral aggregation.

---

## Experimental Results

### Algorithm Benchmark on Raw `channels.csv` (10,000-channel sample, 6D baseline features, external Leiden validation)

| Algorithm | Clusters | Noise (%) | Silhouette | Davies-Bouldin | ARI | NMI | Purity | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HDBSCAN** | 8 | 12.5% | **0.3561** | **1.0180** | **0.4503** | **0.3940** | **0.8732** | 0.452 |
| **K-Means** | 8 | 0.0% | 0.3548 | 1.0548 | 0.2190 | 0.2633 | 0.8605 | 0.139 |
| **DBSCAN** | 7 | 5.2% | 0.2723 | 1.2126 | 0.3383 | 0.3182 | 0.8601 | 0.094 |

### Feature-Engineering Ablation Study (HDBSCAN)

- **Baseline (6D equal weights, 10k):** `Silhouette = 0.3561`, `ARI = 0.4503`, `NMI = 0.3940`, `Purity = 0.8732`, `Noise = 12.5%`
- **Weighted Meta (4D curated + weighted reach, 10k):** `Silhouette = 0.6506`, `ARI = 0.6921`, `NMI = 0.5277`, `Purity = 0.9418`, `Noise = 33.7%`
- **Semantic + UMAP (5k sample):** `Silhouette = 0.4467`, `Purity = 0.8543`, reducing noise to `5.4%` by bridging channels without explicit language markers.

---

## Quick Start

### 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn umap-learn torch transformers tqdm streamlit plotly
```

### 2. Launch the Interactive Dashboard

```bash
streamlit run dashboard/main.py
```

The dashboard includes five sections:
- **Home** — architecture and technology stack overview.
- **Channel Segmentation** — interactive HDBSCAN clustering (`baseline`, `weighted`, `semantic_umap`, `full_posts`), UMAP/PCA 2D maps, radar profiles, and anomaly filtering.
- **Sentiment Analysis** — multilingual XLM-RoBERTa analysis and temporal negative-sentiment trends (includes demo mode if post CSVs are absent).
- **Information Risks & Live Check** — Channel Risk Index (`RiskScorer`), Time-Series Spike Detector (`SpikeDetector`), and real-time single-message checker.
- **Clustering Benchmark** — HDBSCAN vs K-Means vs DBSCAN comparison and Ablation Study with CSV export.

### 3. CLI Pipeline (Optional)

```bash
python3 pipeline.py \
  --data data/raw/post_texts_part_1.csv \
  --clusters data/raw/leiden_clusters.csv \
  --sample 5000 \
  --output data/processed/results.csv
```

---

## Tech Stack

- **Language:** Python 3.10+
- **ML & Dimensionality Reduction:** `scikit-learn` (`HDBSCAN`, `KMeans`, `DBSCAN`, `PCA`, `TF-IDF`, `TruncatedSVD`), `umap-learn`
- **NLP:** `PyTorch`, `HuggingFace Transformers` (`cardiffnlp/twitter-xlm-roberta-base-sentiment`, `intfloat/multilingual-e5-small`)
- **UI & Visualization:** `Streamlit`, `Plotly`