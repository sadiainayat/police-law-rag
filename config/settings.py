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


def _model_ref(name, default):
    """A Hugging Face model id, or the local copy in models/ when scripts/download_reranker.py has fetched it."""
    value = _str(name, default)
    for local in (ROOT / value, ROOT / "models" / value.split("/")[-1]):
        if (local / "config.json").is_file():
            return str(local)
    return value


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

    embedding_model: str = field(default_factory=lambda: _str("EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"))
    embedding_dim: int = field(default_factory=lambda: _int("EMBEDDING_DIM", 1024))  # Titan v2: 256, 512 or 1024
    embed_batch: int = field(default_factory=lambda: _int("EMBED_BATCH", 20))
    # Titan accepts one text per request, so parallel requests are the only way to ingest quickly.
    # They still pass through the EMBED_RPM / EMBED_TPM limiter.
    embed_workers: int = field(default_factory=lambda: _int("EMBED_WORKERS", 4))
    embed_rpm: int = field(default_factory=lambda: _int("EMBED_RPM", 300))
    embed_tpm: int = field(default_factory=lambda: _int("EMBED_TPM", 150000))
    max_retries: int = field(default_factory=lambda: _int("MAX_RETRIES", 6))

    llm_model: str = field(default_factory=lambda: _str("LLM_MODEL", "mistral.ministral-3-8b-instruct"))
    llm_fallback_models: str = field(
        default_factory=lambda: os.getenv("LLM_FALLBACK_MODELS", ""))  # comma-separated Bedrock model IDs
    llm_temperature: str = field(default_factory=lambda: _str("LLM_TEMPERATURE", "0"))  # 0: grounded Q&A should not vary or improvise; empty = model default
    llm_max_output_tokens: int = field(default_factory=lambda: _int("LLM_MAX_OUTPUT_TOKENS", 4096))  # Ministral 3 8B max: 8K

    # Retrieval pipeline: classify -> rewrite / multi-query -> filter -> vector + keyword -> merge -> rerank -> parents.
    retriever: str = field(default_factory=lambda: _str("RETRIEVER", "advanced"))  # advanced | basic (dense only)
    top_k: int = field(default_factory=lambda: _int("TOP_K", 5))  # chunks kept after reranking
    candidate_k: int = field(default_factory=lambda: _int("CANDIDATE_K", 50))  # per search, and size of the merged pool
    reranker_model: str = field(default_factory=lambda: _model_ref("RERANKER_MODEL", "BAAI/bge-reranker-base"))
    rerank_max_length: int = field(default_factory=lambda: _int("RERANK_MAX_LENGTH", 512))  # query + chunk tokens
    parent_window: int = field(default_factory=lambda: _int("PARENT_WINDOW", 1))  # neighbour chunks each side; 0 = off
    query_analysis: bool = field(default_factory=lambda: _str("QUERY_ANALYSIS", "true").lower() == "true")

    aws_region: str = field(default_factory=lambda: _str("AWS_REGION", "us-east-1"))

    # Guardrails against prompt injection and misuse (guardrails/rules.py).
    guardrails: bool = field(default_factory=lambda: _str("GUARDRAILS", "true").lower() == "true")
    max_question_chars: int = field(default_factory=lambda: _int("MAX_QUESTION_CHARS", 1500))
    questions_per_minute: int = field(default_factory=lambda: _int("QUESTIONS_PER_MINUTE", 10))
    max_upload_mb: int = field(default_factory=lambda: _int("MAX_UPLOAD_MB", 80))
    max_upload_files: int = field(default_factory=lambda: _int("MAX_UPLOAD_FILES", 20))

    @property
    def api_key(self):
        """Bedrock API key. boto3 reads the same AWS_BEARER_TOKEN_BEDROCK variable for embeddings."""
        return os.getenv("AWS_BEARER_TOKEN_BEDROCK")

    @property
    def backup_api_key(self):
        """Optional second key, for the language model only (see make_backup_chat_client)."""
        return os.getenv("AWS_BEARER_TOKEN_BEDROCK_FALLBACK")


def get_settings() -> Settings:
    s = Settings()
    if not 0 <= s.chunk_overlap < s.chunk_tokens:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_TOKENS")
    if s.chunk_tokens > 1800:
        raise ValueError("CHUNK_TOKENS must be <= 1800 to keep chunks focused for retrieval")
    if s.embedding_model.startswith("amazon.titan-embed-text-v2") and s.embedding_dim not in (256, 512, 1024):
        raise ValueError("EMBEDDING_DIM must be 256, 512 or 1024 for Titan Text Embeddings v2")
    if s.retriever not in ("advanced", "basic"):
        raise ValueError("RETRIEVER must be 'advanced' or 'basic'")
    if s.top_k < 1 or s.candidate_k < s.top_k or s.parent_window < 0:
        raise ValueError("Need TOP_K >= 1, CANDIDATE_K >= TOP_K and PARENT_WINDOW >= 0")
    return s


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("docling", "docling_core", "docling_ibm_models", "httpx", "RapidOCR", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
