"""
FastAPI routes for DeepEval evaluation endpoints.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
from loguru import logger

from evaluation.evaluator import run_single_evaluation, run_full_suite, load_eval_history
from evaluation.test_cases import HR_TEST_CASES

router = APIRouter(prefix="/evaluate", tags=["evaluation"])


class EvalRequest(BaseModel):
    question: str = Field(..., min_length=3)
    expected_output: str = Field(..., min_length=5)


class SuiteRequest(BaseModel):
    category_filter: Optional[str] = None
    max_cases: Optional[int] = Field(None, ge=1, le=14)


@router.post("/single")
def evaluate_single(request: EvalRequest):
    """Evaluate one question/answer pair with all DeepEval metrics."""
    try:
        return run_single_evaluation(request.question, request.expected_output)
    except Exception as e:
        logger.error(f"Eval error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/suite")
def evaluate_suite(request: SuiteRequest):
    """Run the full pre-defined HR test suite (or filtered by category)."""
    try:
        return run_full_suite(
            category_filter=request.category_filter,
            max_cases=request.max_cases,
        )
    except Exception as e:
        logger.error(f"Suite eval error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/history")
def get_eval_history(limit: int = 50):
    """Return past evaluation results (newest first)."""
    return load_eval_history(limit=limit)


@router.get("/test-cases")
def list_test_cases():
    """Return the pre-defined test cases (without actual_output)."""
    return [
        {
            "input": c.input,
            "expected_output": c.expected_output,
            "category": c.category,
            "tags": c.tags,
        }
        for c in HR_TEST_CASES
    ]
