from pathlib import Path

import pandas as pd

from core.channel_clusterizer import ChannelClusterizer
from core.risk_scorer import RiskScorer, SpikeDetector


def test_risk_scorer_on_clustered_channels(sample_channels_csv: Path):
    df = ChannelClusterizer(min_cluster_size=15, min_samples=5).fit_predict(sample_channels_csv)
    scorer = RiskScorer()
    scored = scorer.score_channels(df)

    assert scored["risk_score"].between(0.0, 100.0).all()
    assert set(scored["risk_level"].unique()).issubset({"Low", "Medium", "High", "Critical"})
    assert (scored["risk_factors"].str.len() > 0).all()

    fake_mean = scored.loc[scored["fake"] == True, "risk_score"].mean()
    clean_small_mean = scored.loc[(scored["fake"] == False) & (scored["participants_count"] < 5000), "risk_score"].mean()
    assert fake_mean > clean_small_mean

    summary = scorer.get_risk_summary(scored)
    assert summary["total"] == len(df)
    assert (
        summary["critical_count"]
        + summary["high_count"]
        + summary["medium_count"]
        + summary["low_count"]
    ) == len(df)


def test_risk_scorer_live_analyze_text():
    scorer = RiskScorer()
    neutral = scorer.analyze_text("Міська рада затвердила оновлений графік транспорту на вихідні.")
    toxic = scorer.analyze_text(
        "ТЕРМІНОВО!!! ШОК!!! МАКСИМАЛЬНИЙ РЕПОСТ!!! "
        "Ці ідіоти та покидьки все знищили!!!"
    )

    assert neutral["risk_level"] == "Low"
    assert toxic["risk_score"] > neutral["risk_score"] + 30.0
    assert toxic["risk_level"] in {"High", "Critical"}
    assert abs((neutral["neg"] + neutral["neu"] + neutral["pos"]) - 1.0) < 0.02
    assert len(toxic["risk_factors"]) >= 2


def test_spike_detector_identifies_crisis_month_and_empty_input():
    detector = SpikeDetector()

    # Empty DataFrame edge case
    empty_ts, empty_alerts = detector.detect_spikes(pd.DataFrame())
    assert empty_ts.empty and empty_alerts.empty

    # 12 months of normal ~20% negative rate, followed by sharp 85% spike in month 10
    rows = []
    for month in range(1, 13):
        n_posts = 20
        n_neg = 17 if month == 10 else 4
        for i in range(n_posts):
            rows.append({
                "date": f"2023-{month:02d}-{(i % 25) + 1:02d}",
                "side": "pro-Ukrainian",
                "sentiment": "negative" if i < n_neg else "neutral",
            })

    df = pd.DataFrame(rows)
    ts_df, alerts_df = detector.detect_spikes(df, freq="M", window=3, z_threshold=1.5, min_posts=5)
    assert len(ts_df) == 12
    assert not alerts_df.empty
    assert "2023-10" in alerts_df["period"].values
    assert alerts_df.loc[alerts_df["period"] == "2023-10", "severity"].iloc[0] in {
        "Elevated Spike",
        "Critical Spike",
    }
