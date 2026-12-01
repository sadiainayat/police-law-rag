"""gemini-embedding-001 with batching, throttling, retries, L2 normalisation and an on-disk cache."""
import hashlib
import logging
import math
import random
import re
import sqlite3
import time
from array import array
from collections import deque
from contextlib import closing

from chunking.recursive_chunker import estimate_tokens

log = logging.getLogger(__name__)
RETRYABLE = {408, 429, 500, 502, 503, 504}


class QuotaExhausted(RuntimeError):
    """Daily quota is gone: waiting a few seconds will not help. Cached work is kept."""


def make_client(settings):
    if not settings.api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
    from google import genai

    # Without a cap, an overloaded model can hold a request open for minutes before the fallback gets a turn.
    return genai.Client(api_key=settings.api_key, http_options=genai.types.HttpOptions(timeout=60_000))


def call_with_retry(fn, max_retries, sleep=time.sleep):
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            code = getattr(exc, "code", None)
            message = str(exc)
            if code == 429 and re.search(r"per ?day|PerDay", message, re.I):
                raise QuotaExhausted(message[:500]) from exc
            transient = (code in RETRYABLE or isinstance(exc, (ConnectionError, TimeoutError))
                         or type(exc).__module__.startswith("httpx"))
            if not transient or attempt == max_retries:
                raise
            hinted = re.search(r"retry(?:Delay| in)['\": ]+(\d+(?:\.\d+)?)s", message, re.I)
            delay = float(hinted.group(1)) + 1 if hinted else min(60, 2 ** attempt + random.random())
            log.warning("Gemini call failed (%s); retry %d/%d in %.0fs", code or type(exc).__name__,
                        attempt + 1, max_retries, delay)
            sleep(delay)


class RateLimiter:
    """Sliding one-minute window over both requests and tokens."""

    def __init__(self, rpm, tpm, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.events = deque()

    def acquire(self, requests, tokens):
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

    def _key(self, text, task):
        raw = f"{self.s.embedding_model}|{self.s.embedding_dim}|{task}|{text}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _call(self, texts, task):
        from google.genai import types

        config = types.EmbedContentConfig(task_type=task, output_dimensionality=self.s.embedding_dim)
        tokens = sum(estimate_tokens(t) for t in texts)

        def request():
            self.limiter.acquire(len(texts), tokens)  # each input counts toward the request quota
            return self.client.models.embed_content(model=self.s.embedding_model, contents=texts, config=config)

        response = call_with_retry(request, self.s.max_retries)
        vectors = [e.values for e in response.embeddings]
        if len(vectors) != len(texts) or any(len(v) != self.s.embedding_dim for v in vectors):
            raise RuntimeError("Unexpected embedding response shape")
        # gemini-embedding-001 only returns unit-length vectors at 3072 dimensions, so normalise here.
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
