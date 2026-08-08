"""
Custom DeepEval LLM judge backed by local Ollama qwen2.5:1.5b.
DeepEval uses this as the grading LLM for all metrics.
"""
import os
import json
import re
from typing import Optional

# Must be set before deepeval is imported to prevent telemetry network calls
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("CONFIDENT_AI_API_KEY", "local")

from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_ollama import OllamaLLM

from config.settings import settings


class OllamaJudge(DeepEvalBaseLLM):
    """Wraps local Ollama as a DeepEval judge LLM."""

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None):
        self._model_name = model or settings.OLLAMA_MODEL
        self._base_url = base_url or settings.OLLAMA_BASE_URL
        super().__init__()

    def load_model(self) -> OllamaLLM:
        return OllamaLLM(
            model=self._model_name,
            base_url=self._base_url,
            temperature=0.0,
            num_predict=1024,
            num_ctx=4096,
        )

    def generate(self, prompt: str, *args, **kwargs) -> str:
        llm = self.load_model()
        response = llm.invoke(prompt)
        # Small models may not return valid JSON — attempt repair
        return _ensure_json(response)

    async def a_generate(self, prompt: str, *args, **kwargs) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self._model_name


def _ensure_json(text: str) -> str:
    """Return text as-is if it contains JSON; otherwise wrap in a minimal valid structure."""
    # Try to extract a JSON object from anywhere in the response
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            json.loads(match.group(0))
            return match.group(0)
        except json.JSONDecodeError:
            pass
    # Fallback: return the raw text so DeepEval can parse what it can
    return text
