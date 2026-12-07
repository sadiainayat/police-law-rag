"""Evaluation. Offline checks always run; retrieval/answer checks run with --online (uses API quota).

    python -m evaluation.evaluate_retrieval
    python -m evaluation.evaluate_retrieval --online
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import pymupdf

from chunking.chunking_router import route_and_chunk
from chunking.recursive_chunker import estimate_tokens
from config.settings import get_settings, setup_logging
from gateway.layout_analyzer import normalise
from gateway.pdf_extractor import extract_document
from generation.answer_generator import NOT_FOUND
from pipeline import discover, doc_id_for

HERE = Path(__file__).resolve().parent


def words(text):
    return Counter(re.findall(r"[a-z]{3,}|\d+", normalise(text).lower()))


def element_text(element):
    if element["type"] == "table" or "rows" in element:
        return " ".join([element.get("caption", ""), element.get("markdown", "")])
    return element.get("text", "")


def extraction_recall(path, data):
    """Share of the PDF text layer's words that survived extraction (born-digital pages only).
    Page headers and footers are dropped on purpose, so this will not reach 1.0. It says nothing about OCR."""
    digital = {p["page"] for p in data["classification"]["pages"] if not p["needs_ocr"] and p["native_chars"] > 80}
    if not digital:
        return None
    with pymupdf.open(path) as doc:
        reference = words(" ".join(doc[n - 1].get_text() for n in digital))
    got = words(" ".join(element_text(e) for e in data["elements"] if e["page"] in digital))
    return round(sum((reference & got).values()) / max(sum(reference.values()), 1), 3)


def chunk_quality(chunks, settings):
    sizes = sorted(estimate_tokens(c["text"]) for c in chunks)
    if not sizes:
        return {"chunks": 0}
    tables = [c for c in chunks if c["metadata"]["content_type"] == "table"]
    return {
        "chunks": len(chunks),
        "median_tokens": sizes[len(sizes) // 2],
        "max_tokens": sizes[-1],
        # 150 allows for the "Document:/Section:" context header added after splitting.
        "oversize": sum(s > settings.chunk_tokens + 150 for s in sizes),
        "over_model_limit": sum(s > 2048 for s in sizes),
        "tiny": sum(s < 40 for s in sizes),
        "table_chunks": len(tables),
        "bad_pages": sum(not 1 <= c["metadata"]["page_start"] <= c["metadata"]["page_end"] for c in chunks),
    }


def offline(settings):
    expected = json.loads((HERE / "expected_labels.json").read_text(encoding="utf-8"))
    result, checks, passed = {}, 0, 0
    for path in discover(settings.input_dir):
        try:
            data = extract_document(path, settings)
        except Exception as exc:
            result[path.name] = {"error": str(exc)}
            continue
        chunks = route_and_chunk(data, doc_id_for(path, settings.input_dir), settings)
        info = data["classification"]
        have = set(info["labels"]) | ({"urdu"} if info["urdu_pages"] else set())
        want = next((v for k, v in expected.items() if k in path.name), [])
        checks += len(want)
        passed += len(set(want) & have)
        result[path.name] = {"extraction_recall": extraction_recall(path, data), "labels": info["labels"],
                             "expected_missing": sorted(set(want) - have),
                             "pages_without_text": len(info["pages_without_text"]),
                             "warnings": len(data["warnings"]), **chunk_quality(chunks, settings)}
    return {"documents": result, "classification_label_recall": round(passed / checks, 3) if checks else None,
            "classification_checks": checks}


def matches(hit, expect):
    m = hit["metadata"]
    return (expect["doc"].lower() in m["doc_name"].lower()
            and all(k.lower() in hit["text"].lower() for k in expect.get("contains", [])))


def online(settings, with_answers=True):
    from pipeline import RAGPipeline

    pipe = RAGPipeline(settings)
    queries = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    rows = []
    for q in queries:
        started = time.perf_counter()
        hits, trace = pipe.retriever.retrieve_with_trace(q["question"])
        expected = q.get("expected", [])
        ranks = [next((i for i, h in enumerate(hits, 1) if matches(h, e)), None) for e in expected]
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "retrieved": [f"{h['metadata']['doc_name']} p.{h['metadata']['pages']}" for h in hits],
               "retrieval_seconds": round(time.perf_counter() - started, 1),
               "query_type": trace.get("query_type"), "searched": trace.get("queries"),
               "retrieval_warnings": trace.get("warnings", [])}
        if expected:
            row["hit"] = all(ranks)  # multi-document questions need every expected source
            row["reciprocal_rank"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
        if with_answers:
            result = pipe.generator.answer(q["question"], hits)
            row["answer"] = result["answer"]
            row["warning"] = result.get("warning")
            if not expected:
                row["correctly_refused"] = NOT_FOUND.lower()[:-1] in result["answer"].lower()
            else:
                cited = result["sources"]
                row["attribution_ok"] = any(e["doc"].lower() in s["document"].lower()
                                            for e in expected for s in cited)
                # Cheap grounding screen: every number in the answer should occur in a cited passage.
                context = " ".join(hits[s["n"] - 1]["text"] for s in cited)
                body = re.sub(r"\[[\d,\s]+\]", " ", result["answer"])
                row["ungrounded_numbers"] = sorted(set(re.findall(r"\d{2,}", body))
                                                   - set(re.findall(r"\d{2,}", context + q["question"])))
        rows.append(row)

    def rate(key):
        values = [r[key] for r in rows if key in r]
        return round(sum(values) / len(values), 3) if values else None

    return {"queries": rows, "hit_rate": rate("hit"), "mrr": rate("reciprocal_rank"),
            "attribution_rate": rate("attribution_ok"), "refusal_rate": rate("correctly_refused")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true", help="run retrieval and answer checks (uses Bedrock)")
    parser.add_argument("--retrieval-only", action="store_true", help="with --online, skip answer generation")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    setup_logging()
    settings = get_settings()
    report = {"offline": offline(settings)}

    print(f"{'document':<62}{'recall':>7}{'chunks':>7}{'max':>6}{'over':>5}{'tiny':>5}  missing labels")
    for name, r in report["offline"]["documents"].items():
        if "error" in r:
            print(f"{name[:60]:<62} ERROR {r['error']}")
            continue
        print(f"{name[:60]:<62}{r['extraction_recall'] if r['extraction_recall'] is not None else '-':>7}"
              f"{r['chunks']:>7}{r.get('max_tokens', 0):>6}{r.get('oversize', 0):>5}{r.get('tiny', 0):>5}  "
              f"{','.join(r['expected_missing'])}")
    print("classification label recall:", report["offline"]["classification_label_recall"],
          f"({report['offline']['classification_checks']} hand-assigned labels)")

    if args.online:
        if not settings.api_key:
            print("AWS_BEARER_TOKEN_BEDROCK is not set: online evaluation skipped.")
        else:
            report["online"] = online(settings, not args.retrieval_only)
            for key in ("hit_rate", "mrr", "attribution_rate", "refusal_rate"):
                print(f"{key}: {report['online'][key]}")
            print("Read each answer in the report: automatic checks cannot prove an answer is correct.")
    (HERE / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Full report:", HERE / "report.json")


if __name__ == "__main__":
    main()
