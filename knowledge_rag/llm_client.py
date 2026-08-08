"""
LLM client: calls local Ollama LLM via LangChain's OllamaLLM.
"""
from langchain_ollama import OllamaLLM
from loguru import logger
from config.settings import settings

_llm: OllamaLLM | None = None


def get_llm() -> OllamaLLM:
    global _llm
    if _llm is None:
        logger.info(f"Initializing Ollama LLM: {settings.OLLAMA_MODEL}")
        _llm = OllamaLLM(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.1,        # low temp for factual HR answers
            num_predict=512,        # qwen2.5:1.5b context budget
            num_ctx=4096,
        )
    return _llm


def generate_answer(prompt: str) -> str:
    """Generate an answer using the local Ollama LLM."""
    llm = get_llm()
    try:
        response = llm.invoke(prompt)
        return response.strip()
    except Exception as e:
        logger.error(f"LLM generation failed: {e}")
        raise
