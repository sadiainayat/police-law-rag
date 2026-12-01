"""All tunables in one place. Every value can be overridden in .env or the environment."""
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _str(name, default):
    return os.getenv(name) or str(default)


def _int(name, default):
    return int(_str(name, default))


def _path(name, default):
    p = Path(_str(name, default))
    return p if p.is_absolute() else ROOT / p


@dataclass
class Settings:
    input_dir: Path = field(default_factory=lambda: _path("INPUT_DIR", "documents/input"))
    extracted_dir: Path = field(default_factory=lambda: _path("EXTRACTED_DIR", "extracted_data"))
    db_dir: Path = field(default_factory=lambda: _path("DB_DIR", "chroma_db"))
    collection: str = field(default_factory=lambda: _str("COLLECTION", "police_rag"))

    chunk_tokens: int = field(default_factory=lambda: _int("CHUNK_TOKENS", 800))
    chunk_overlap: int = field(default_factory=lambda: _int("CHUNK_OVERLAP", 120))

    page_batch: int = field(default_factory=lambda: _int("PAGE_BATCH", 12))
    ocr_scale: float = field(default_factory=lambda: float(_str("OCR_SCALE", 2.0)))

    # Off by default: Urdu text layers have been seen to return wrong digits (page shows 500, text says 511).
    index_urdu_text: bool = field(default_factory=lambda: _str("INDEX_URDU_TEXT", "false").lower() == "true")

    embedding_model: str = field(default_factory=lambda: _str("EMBEDDING_MODEL", "gemini-embedding-001"))
    embedding_dim: int = field(default_factory=lambda: _int("EMBEDDING_DIM", 768))
    embed_batch: int = field(default_factory=lambda: _int("EMBED_BATCH", 20))
    embed_rpm: int = field(default_factory=lambda: _int("EMBED_RPM", 90))
    embed_tpm: int = field(default_factory=lambda: _int("EMBED_TPM", 28000))
    max_retries: int = field(default_factory=lambda: _int("MAX_RETRIES", 6))

    llm_model: str = field(default_factory=lambda: _str("LLM_MODEL", "gemini-3.5-flash-lite"))
    llm_fallback_models: str = field(
        default_factory=lambda: _str("LLM_FALLBACK_MODELS", "gemini-3.1-flash-lite,gemini-3.8-flash"))
    llm_temperature: str = field(default_factory=lambda: _str("LLM_TEMPERATURE", ""))  # empty = model default
    llm_max_output_tokens: int = field(default_factory=lambda: _int("LLM_MAX_OUTPUT_TOKENS", 4096))

    top_k: int = field(default_factory=lambda: _int("TOP_K", 6))

    @property
    def api_key(self):
        return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def get_settings() -> Settings:
    s = Settings()
    if not 0 <= s.chunk_overlap < s.chunk_tokens:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_TOKENS")
    if s.chunk_tokens > 1800:
        raise ValueError("CHUNK_TOKENS must be <= 1800: gemini-embedding-001 accepts 2048 tokens per input")
    return s


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("docling", "docling_core", "docling_ibm_models", "httpx", "RapidOCR", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
