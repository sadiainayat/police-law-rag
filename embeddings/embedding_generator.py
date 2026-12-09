"""Amazon Titan Text Embeddings v2 on Bedrock, with throttling, retries, L2 normalisation and an on-disk cache."""
import hashlib
import json
import logging
import math
import random
import re
import sqlite3
import threading
import time
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from chunking.recursive_chunker import estimate_tokens

log = logging.getLogger(__name__)
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_INPUT_CHARS = 45_000  # Titan v2 allows 50,000 characters or 8,192 tokens; keep a margin


class QuotaExhausted(RuntimeError):
    """Daily quota is gone: waiting a few seconds will not help. Cached work is kept."""


def _require_key(settings):
    if not settings.api_key:
        raise RuntimeError("AWS_BEARER_TOKEN_BEDROCK is not set. Copy .env.example to .env and add your Bedrock API key.")


def make_client(settings):
    """bedrock-runtime client for embeddings. boto3 reads the Bedrock API key from AWS_BEARER_TOKEN_BEDROCK."""
    _require_key(settings)
    import boto3
    from botocore.config import Config

    # Retries are done by call_with_retry; a timeout stops a stuck request from blocking ingestion.
    config = Config(read_timeout=60, connect_timeout=10, retries={"max_attempts": 1, "mode": "standard"})
    return boto3.client("bedrock-runtime", region_name=settings.aws_region, config=config)


def make_chat_client(settings):
    """OpenAI-compatible Chat Completions client pointed at Bedrock."""
    _require_key(settings)
    from openai import OpenAI

    base_url = f"https://bedrock-runtime.{settings.aws_region}.amazonaws.com/openai/v1"
    # Without a cap, an overloaded model can hold a request open for minutes before the fallback gets a turn.
    return OpenAI(api_key=settings.api_key, base_url=base_url, timeout=60, max_retries=0)


def make_backup_chat_client(settings):
    """Chat client for the backup key. It goes through the Bedrock Mantle endpoint, which has the language model
    but not the Titan embedding model, so embeddings have no backup."""
    from openai import OpenAI

    base_url = f"https://bedrock-mantle.{settings.aws_region}.api.aws/v1"
    return OpenAI(api_key=settings.backup_api_key, base_url=base_url, timeout=60, max_retries=0)


TRANSIENT_NAMES = {"EndpointConnectionError", "ConnectTimeoutError", "ReadTimeoutError", "APIConnectionError",
                   "APITimeoutError"}


def status_code(exc):
    """HTTP status from an OpenAI, botocore or test exception, or None."""
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and isinstance(response, dict):  # botocore ClientError
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    code = getattr(exc, "code", None)
    if status is None and isinstance(code, int):
        status = code
    return status


def call_with_retry(fn, max_retries, sleep=time.sleep):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            code = status_code(exc)
            message = str(exc)
            if code == 429 and re.search(r"per ?day|PerDay", message, re.I):
                raise QuotaExhausted(message[:500]) from exc
            transient = (code in RETRYABLE or isinstance(exc, (ConnectionError, TimeoutError))
                         or type(exc).__name__ in TRANSIENT_NAMES or type(exc).__module__.startswith("httpx"))
            if not transient or attempt == max_retries:
                raise
            hinted = re.search(r"retry(?:Delay| in)['\": ]+(\d+(?:\.\d+)?)s", message, re.I)
            delay = float(hinted.group(1)) + 1 if hinted else min(60, 2 ** attempt + random.random())
            log.warning("Bedrock call failed (%s); retry %d/%d in %.0fs", code or type(exc).__name__,
                        attempt + 1, max_retries, delay)
            sleep(delay)


class RateLimiter:
    """Sliding one-minute window over both requests and tokens."""

    def __init__(self, rpm, tpm, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.events = deque()
        self.lock = threading.Lock()  # embedding requests run in parallel threads

    def acquire(self, requests, tokens):
        # Holding the lock while sleeping is intended: every other thread would have to wait for the window too.
        with self.lock:
            while True:
                now = self.clock()
                while self.events and now - self.events[0][0] >= 60:
                    self.events.popleft()
                used_requests = sum(e[1] for e in self.events)
                used_tokens = sum(e[2] for e in self.events)
                if not self.events or (used_requests + requests <= self.rpm and used_tokens + tokens <= self.tpm):
                    self.events.append((now, requests, tokens))
                    return
                self.sleep(max(0.5, 60 - (now - self.events[0][0])))


class EmbeddingGenerator:
    def __init__(self, settings, client=None):
        self.s = settings
        self._client = client
        self.limiter = RateLimiter(settings.embed_rpm, settings.embed_tpm)
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = settings.db_dir / "embedding_cache.sqlite"
        with closing(sqlite3.connect(self.cache_path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, vector BLOB)")

    @property
    def client(self):
        self._client = self._client or make_client(self.s)
        return self._client

    def _key(self, text, task=None):
        # Titan v2 returns the same vector whatever the task, so documents and queries share cache entries.
        raw = f"{self.s.embedding_model}|{self.s.embedding_dim}|{text}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _embed_one(self, text):
        if len(text) > MAX_INPUT_CHARS:
            # Titan v2 rejects more than 8,192 tokens / 50,000 characters. Chunks are far smaller; this guards
            # long pasted questions. Say so instead of failing or truncating silently.
            log.warning("Embedding input of %d characters truncated to %d (Titan v2 limit)", len(text), MAX_INPUT_CHARS)
            text = text[:MAX_INPUT_CHARS]
        body = json.dumps({"inputText": text, "dimensions": self.s.embedding_dim, "normalize": True})

        def request():
            self.limiter.acquire(1, estimate_tokens(text))  # Titan takes one text per request
            return self.client.invoke_model(modelId=self.s.embedding_model, body=body,
                                            contentType="application/json", accept="application/json")

        response = call_with_retry(request, self.s.max_retries)
        return json.loads(response["body"].read())["embedding"]

    def _call(self, texts, task):
        # Titan v2 has no query/document task type, so `task` is unused here.
        workers = max(1, min(self.s.embed_workers, len(texts)))
        if workers == 1:
            vectors = [self._embed_one(t) for t in texts]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                vectors = list(pool.map(self._embed_one, texts))  # map keeps the input order
        if len(vectors) != len(texts) or any(len(v) != self.s.embedding_dim for v in vectors):
            raise RuntimeError("Unexpected embedding response shape")
        # Titan already normalises when asked; normalise again so the store never depends on it.
        out = []
        for v in vectors:
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out

    def _batches(self, items):
        batch, tokens = [], 0
        for key, text in items:
            cost = estimate_tokens(text)
            full = len(batch) >= min(self.s.embed_batch, 100, self.s.embed_rpm)
            if batch and (full or tokens + cost > self.s.embed_tpm):
                yield batch
                batch, tokens = [], 0
            batch.append((key, text))
            tokens += cost
        if batch:
            yield batch

    def _embed(self, texts, task, progress=None):
        keys = [self._key(t, task) for t in texts]
        found = {}
        with closing(sqlite3.connect(self.cache_path)) as db:
            for key in set(keys):
                row = db.execute("SELECT vector FROM cache WHERE key=?", (key,)).fetchone()
                if row:
                    found[key] = list(array("f", row[0]))
            todo = list({k: t for k, t in zip(keys, texts) if k not in found}.items())
            done = 0
            for batch in self._batches(todo):
                vectors = self._call([t for _, t in batch], task)
                with db:  # commit per batch so a crash or quota stop loses nothing
                    for (key, _), vector in zip(batch, vectors):
                        db.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (key, array("f", vector).tobytes()))
                        found[key] = vector
                done += len(batch)
                if progress:
                    progress(done, len(todo))
        return [found[k] for k in keys]

    def embed_documents(self, texts, progress=None):
        return self._embed(texts, "RETRIEVAL_DOCUMENT", progress)

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]
