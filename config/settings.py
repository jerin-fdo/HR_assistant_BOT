from pydantic_settings import BaseSettings
from pathlib import Path

# Absolute project root — stable regardless of which directory the process starts from
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def _resolve(p: str) -> Path:
    """Return p as absolute path, resolving relative paths against PROJECT_ROOT."""
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _abs_sqlite_url(url: str) -> str:
    """Rewrite a sqlite:/// URL so the file path is absolute."""
    if not url.startswith("sqlite:///"):
        return url
    rel = url[len("sqlite:///"):].lstrip("./")
    return f"sqlite:///{PROJECT_ROOT / rel}"


class Settings(BaseSettings):
    # Database — defaults to SQLite. Set DATABASE_URL in config/.env for PostgreSQL.
    DATABASE_URL: str = f"sqlite:///{PROJECT_ROOT}/database/hr_assistant.db"

    # Legacy PostgreSQL fields (ignored when DATABASE_URL is set)
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "hr_assistant"
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "password"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen2.5:1.5b"

    # Embeddings
    EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"

    # FAISS — stored as strings so they can be overridden via .env
    FAISS_INDEX_PATH: str = "database/faiss_store/hr_index.faiss"
    FAISS_METADATA_PATH: str = "database/faiss_store/hr_metadata.pkl"

    # LlamaParse (optional)
    LLAMA_CLOUD_API_KEY: str = ""

    # PDF source directory
    PDF_CONTEXT_DIR: str = "pdf context"

    # Chunking
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # Retrieval
    TOP_K_FAISS: int = 10
    TOP_K_RERANK: int = 5
    CONFIDENCE_THRESHOLD: float = 0.4

    # ── resolved absolute paths ──────────────────────────────────────────────

    @property
    def postgres_url(self) -> str:
        """Active DB URL — SQLite paths are made absolute."""
        if self.is_sqlite:
            return _abs_sqlite_url(self.DATABASE_URL)
        return self.DATABASE_URL

    @property
    def is_sqlite(self) -> bool:
        return self.DATABASE_URL.startswith("sqlite")

    @property
    def abs_faiss_index(self) -> Path:
        return _resolve(self.FAISS_INDEX_PATH)

    @property
    def abs_faiss_metadata(self) -> Path:
        return _resolve(self.FAISS_METADATA_PATH)

    @property
    def abs_pdf_dir(self) -> Path:
        return _resolve(self.PDF_CONTEXT_DIR)

    class Config:
        # Absolute path so .env is found from any CWD
        env_file = str(PROJECT_ROOT / "config" / ".env")
        extra = "ignore"


settings = Settings()
