import importlib.machinery
import importlib.util
import sys
import types

import pandas as pd


def _import_sentiment_analyzer():
    """Import SentimentAnalyzer, stubbing torch/transformers only if absent in CI."""
    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.__spec__ = importlib.machinery.ModuleSpec("torch", None)
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = torch_stub

    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tr_stub = types.ModuleType("transformers")
        tr_stub.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
        tr_stub.AutoTokenizer = object
        tr_stub.AutoModelForSequenceClassification = object
        tr_stub.pipeline = lambda *args, **kwargs: None
        sys.modules["transformers"] = tr_stub

    from core.sentiment_analyzer import SentimentAnalyzer
    return SentimentAnalyzer


def test_sentiment_analyzer_batch_and_dataframe():
    SentimentAnalyzer = _import_sentiment_analyzer()
    analyzer = SentimentAnalyzer()

    # Inject lightweight mock HuggingFace pipeline
    def mock_pipe(batch, truncation=True, max_length=128, top_k=None):
        outputs = []
        for text in batch:
            if "добре" in text.lower():
                outputs.append([
                    {"label": "LABEL_0", "score": 0.05},
                    {"label": "LABEL_1", "score": 0.15},
                    {"label": "LABEL_2", "score": 0.80},
                ])
            else:
                outputs.append([
                    {"label": "LABEL_0", "score": 0.75},
                    {"label": "LABEL_1", "score": 0.20},
                    {"label": "LABEL_2", "score": 0.05},
                ])
        return outputs

    analyzer._pipeline = mock_pipe

    batch_res = analyzer.analyze_batch(["Усе добре", "Погана подія"], show_progress=False)
    assert batch_res[0]["label"] == "positive"
    assert batch_res[0]["pos"] == 0.80
    assert batch_res[1]["label"] == "negative"
    assert batch_res[1]["neg"] == 0.75

    df = pd.DataFrame({"clean_text": ["Усе добре сьогодні", "Тривожні новини"]})
    out_df = analyzer.analyze_dataframe(df)
    for col in ["sentiment", "sentiment_score", "sent_neg", "sent_neu", "sent_pos"]:
        assert col in out_df.columns
    assert list(out_df["sentiment"]) == ["positive", "negative"]


def test_sentiment_analyzer_error_recovery():
    SentimentAnalyzer = _import_sentiment_analyzer()
    analyzer = SentimentAnalyzer()

    def failing_pipe(*args, **kwargs):
        raise RuntimeError("Simulated inference failure")

    analyzer._pipeline = failing_pipe
    res = analyzer.analyze_batch(["текст один", "текст два"], show_progress=False)
    assert len(res) == 2
    assert all(item["label"] is None for item in res)
