"""
Evaluator: runs HR test cases through the RAG pipeline then scores them with DeepEval.
Results are persisted to database/eval_results/results.jsonl.
"""
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from loguru import logger

# project root on sys.path so imports work when run as a script
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from knowledge_rag.rag_pipeline import run_rag_pipeline
from evaluation.test_cases import HR_TEST_CASES, HRTestCase
from evaluation.metrics import get_metrics, METRIC_LABELS
from config.settings import PROJECT_ROOT

_RESULTS_PATH = PROJECT_ROOT / "database" / "eval_results" / "results.jsonl"


def _build_llm_test_case(hr_case: HRTestCase, pipeline_result: Dict[str, Any]) -> LLMTestCase:
    """Map RAG pipeline output to a DeepEval LLMTestCase."""
    context_chunks = [c.get("content", "") for c in pipeline_result.get("_ranked_chunks", [])]
    return LLMTestCase(
        input=hr_case.input,
        actual_output=pipeline_result["answer"],
        expected_output=hr_case.expected_output,
        retrieval_context=context_chunks if context_chunks else [pipeline_result["answer"]],
        context=context_chunks if context_chunks else [pipeline_result["answer"]],
    )


def run_single_evaluation(question: str, expected_output: str) -> Dict[str, Any]:
    """
    Run a single question through the RAG pipeline and evaluate with DeepEval.
    Returns a result dict with metric scores.
    """
    logger.info(f"Evaluating: {question[:60]}...")

    # 1. Get RAG answer
    pipeline_result = run_rag_pipeline(question)
    actual_output = pipeline_result["answer"]
    citations = pipeline_result.get("citations", [])

    # 2. Build retrieval context from citations (best effort)
    context_chunks = pipeline_result.get("_ranked_chunks", [])
    retrieval_context = [c.get("content", "") for c in context_chunks] if context_chunks else [actual_output]

    # 3. Build LLMTestCase
    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
        context=retrieval_context,
    )

    # 4. Run metrics
    metrics = get_metrics()
    metric_results: Dict[str, Any] = {}
    for metric in metrics:
        try:
            metric.measure(test_case)
            name = type(metric).__name__
            metric_results[name] = {
                "score": round(float(metric.score), 4),
                "passed": metric.is_successful(),
                "reason": getattr(metric, "reason", ""),
                "label": METRIC_LABELS.get(name, name),
            }
        except Exception as e:
            name = type(metric).__name__
            logger.warning(f"Metric {name} failed: {e}")
            metric_results[name] = {
                "score": None,
                "passed": None,
                "reason": f"Error: {str(e)[:120]}",
                "label": METRIC_LABELS.get(name, name),
            }

    result = {
        "eval_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "question": question,
        "expected_output": expected_output,
        "actual_output": actual_output,
        "confidence_score": pipeline_result.get("confidence_score", 0.0),
        "guardrail_triggered": pipeline_result.get("guardrail_triggered", False),
        "latency_ms": pipeline_result.get("latency_ms", 0),
        "citations": citations,
        "metrics": metric_results,
        "overall_score": _compute_overall(metric_results),
    }

    _save_result(result)
    return result


def run_full_suite(
    category_filter: Optional[str] = None,
    max_cases: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Run all pre-defined test cases (optionally filtered by category).
    Returns list of result dicts.
    """
    cases = HR_TEST_CASES
    if category_filter:
        cases = [c for c in cases if c.category == category_filter]
    if max_cases:
        cases = cases[:max_cases]

    results = []
    for i, hr_case in enumerate(cases):
        logger.info(f"[{i+1}/{len(cases)}] {hr_case.category} | {hr_case.input[:50]}")
        try:
            result = run_single_evaluation(hr_case.input, hr_case.expected_output)
            result["category"] = hr_case.category
            result["tags"] = hr_case.tags
            results.append(result)
        except Exception as e:
            logger.error(f"Evaluation failed for case {i+1}: {e}")
            results.append({
                "eval_id": str(uuid.uuid4()),
                "timestamp": datetime.utcnow().isoformat(),
                "question": hr_case.input,
                "category": hr_case.category,
                "error": str(e),
                "overall_score": None,
            })

    return results


def load_eval_history(limit: int = 50) -> List[Dict[str, Any]]:
    """Load past evaluation results from disk."""
    if not _RESULTS_PATH.exists():
        return []
    lines = _RESULTS_PATH.read_text(encoding="utf-8").strip().splitlines()
    results = []
    for line in lines[-limit:]:
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(results))  # newest first


def _save_result(result: Dict[str, Any]) -> None:
    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_RESULTS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, default=str) + "\n")


def _compute_overall(metric_results: Dict[str, Any]) -> Optional[float]:
    """Average of all non-None scores (excluding hallucination, which is inverted)."""
    scores = []
    for name, data in metric_results.items():
        score = data.get("score")
        if score is None:
            continue
        if "Hallucination" in name:
            scores.append(1.0 - score)  # invert: lower hallucination = better
        else:
            scores.append(score)
    return round(sum(scores) / len(scores), 4) if scores else None
