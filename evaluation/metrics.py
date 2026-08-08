"""
DeepEval metric definitions.
All metrics use the local OllamaJudge (qwen2.5:1.5b) — no external API calls.
"""
import os

# Opt out of deepeval telemetry/cloud before any deepeval imports
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("CONFIDENT_AI_API_KEY", "local")

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric,
)

THRESHOLD = 0.5

# Judge is created lazily — not at import time — to avoid deepeval startup network calls
_judge = None


def _get_judge():
    global _judge
    if _judge is None:
        from evaluation.ollama_judge import OllamaJudge
        _judge = OllamaJudge()
    return _judge


def get_metrics() -> list:
    """Return configured DeepEval metrics using the local Ollama judge."""
    judge = _get_judge()
    return [
        AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            verbose_mode=False,
        ),
        FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            verbose_mode=False,
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            verbose_mode=False,
        ),
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            verbose_mode=False,
        ),
        HallucinationMetric(
            threshold=0.5,
            model=judge,
            include_reason=True,
            verbose_mode=False,
        ),
    ]


METRIC_LABELS = {
    "AnswerRelevancyMetric": "Answer Relevancy",
    "FaithfulnessMetric": "Faithfulness",
    "ContextualPrecisionMetric": "Contextual Precision",
    "ContextualRecallMetric": "Contextual Recall",
    "HallucinationMetric": "Hallucination ↓",
}
