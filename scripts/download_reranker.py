"""Download the BGE reranker into models/bge-reranker-base using parallel, resumable range requests.

Why: on a slow or throttled connection the normal Hugging Face download of the 1.1 GB model file can crawl or stall.
Several connections at once are several times faster, and a restart carries on where it stopped. The finished file
is checked against the SHA-256 that Hugging Face publishes.

    python scripts/download_reranker.py [--repo BAAI/bge-reranker-base] [--connections 16]

Afterwards the retriever uses the local copy automatically (see RERANKER_MODEL in .env.example).
"""
import argparse
import hashlib
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import get_hf_file_metadata, hf_hub_url

SMALL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
               "sentencepiece.bpe.model"]
WEIGHTS = "model.safetensors"
PIECE = 16 * 1024 * 1024


def fetch(url, start=None, end=None, attempts=8):
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "rag-model-downloader"})
            if start is not None:
                request.add_header("Range", f"bytes={start}-{end}")
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if start is not None and len(data) != end - start + 1:
                raise IOError(f"short read: {len(data)} of {end - start + 1} bytes")
            return data
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            time.sleep(min(30, 2 ** attempt))
            print(f"  retry {attempt + 1} after {type(exc).__name__}", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="BAAI/bge-reranker-base")
    parser.add_argument("--connections", type=int, default=16)
    args = parser.parse_args()
    target = Path(__file__).resolve().parent.parent / "models" / args.repo.split("/")[-1]
    target.mkdir(parents=True, exist_ok=True)

    for name in SMALL_FILES:
        if not (target / name).exists():
            (target / name).write_bytes(fetch(hf_hub_url(args.repo, name)))
    print("small files ready")

    url = hf_hub_url(args.repo, WEIGHTS)
    meta = get_hf_file_metadata(url)
    size, expected = meta.size, (meta.etag or "").strip('"')
    weights, marks = target / WEIGHTS, target / (WEIGHTS + ".done")
    if weights.exists() and weights.stat().st_size == size and not marks.exists() and sha256(weights) == expected:
        print("model already complete and verified")
        return 0

    pieces = [(i, i * PIECE, min(size, (i + 1) * PIECE) - 1) for i in range((size + PIECE - 1) // PIECE)]
    finished = set(int(x) for x in marks.read_text().split()) if marks.exists() and weights.exists() else set()
    if not weights.exists() or weights.stat().st_size != size:
        with open(weights, "wb") as f:
            f.truncate(size)  # preallocate so pieces can be written in any order
        finished = set()
        marks.write_text("")
    lock, started = threading.Lock(), time.time()
    todo = [p for p in pieces if p[0] not in finished]
    print(f"{size / 1e6:.0f} MB in {len(pieces)} pieces; {len(todo)} to fetch with {args.connections} connections", flush=True)

    def work(piece):
        index, start, end = piece
        data = fetch(url, start, end)
        with lock:
            with open(weights, "r+b") as f:
                f.seek(start)
                f.write(data)
            with open(marks, "a") as f:
                f.write(f"{index}\n")
            finished.add(index)
            done = sum(min(size, (i + 1) * PIECE) - i * PIECE for i in finished)
            print(f"  {done / 1e6:7.0f} / {size / 1e6:.0f} MB  ({done / 1e6 / max(1, time.time() - started):.2f} MB/s)", flush=True)

    with ThreadPoolExecutor(max_workers=args.connections) as pool:
        list(pool.map(work, todo))  # raises the first failure instead of hiding it

    print("verifying checksum ...", flush=True)
    if sha256(weights) != expected:
        weights.unlink()
        marks.unlink(missing_ok=True)
        print("CHECKSUM MISMATCH: file deleted, run again", file=sys.stderr)
        return 1
    marks.unlink(missing_ok=True)
    print(f"OK: {weights}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
