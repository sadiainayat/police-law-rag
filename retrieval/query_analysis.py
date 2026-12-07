"""Query classifier, query rewriting and multi-query generation (all with Ministral).

normal  -> searched as written (no extra model call after classification)
vague   -> rewritten into one specific, self-contained search query
complex -> split into several focused sub-queries; results are merged afterwards

Any model failure degrades to simple rules and is reported as a warning. It never blocks retrieval.
"""
import json
import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

KINDS = ("vague", "complex", "normal")
MAX_SUB_QUERIES = 4

CLASSIFY_PROMPT = """You label search questions for a library of Pakistani laws, police rules, court judgments and statistics.
Reply with exactly one word: vague, complex or normal.

vague   = too short or unclear to search as written, or depends on missing context.
          Examples: "police powers?", "what about arrest", "tell me about bail", "rules"
complex = asks several things at once, compares documents or laws, or needs facts from different places.
          Examples: "Compare who administers the police under the Balochistan and KP Police Acts",
                    "What is the punishment for section 489-F and what did the reform report say about it?"
normal  = one clear, specific question.
          Examples: "What is the punishment for theft under section 379 of the Pakistan Penal Code?",
                    "Who is the chief data officer under Standing Order 02?"
"""

REWRITE_PROMPT = """Expand the user's short or unclear search into a clearer search query of at most 15 words for a library of
PAKISTANI laws, police rules, court judgments and statistics. Keep the user's own words and add only general topic words
that a legal document on this topic would contain. Example: "bail" -> "bail grant refusal conditions accused court".
Use NO digits, section numbers, Act names, years or formatting, name no country, and do not answer the question.
Reply with the query only, on one line."""
MULTI_PROMPT = f"""Split the user's question into at most {MAX_SUB_QUERIES} short, standalone search queries, one for each thing it asks
or each law or document it mentions. Keep every section number, year, name and figure exactly as written.
NEVER add the name of any Act, rule, report, court, year or number that is not in the question, never mention another
country, and never use placeholders in brackets. Do not answer.
Reply with a JSON list of strings and nothing else, for example ["query one", "query two"]."""

COMPLEX_HINT = re.compile(r"\b(compare|comparison|difference|differences|versus|vs\.?|both|respectively|as well as|"
                          r"in addition|each of)\b", re.I)
SPECIFIC_HINT = re.compile(r"\d|\b(section|article|act|order|rules?|ordinance|regulations?|code|schedule)\b", re.I)


@dataclass
class QueryPlan:
    kind: str                    # vague | complex | normal
    queries: list                # every query to search; the first is the original or its rewrite
    search_query: str            # the single query the reranker and the answer should be judged against
    rewritten: str = ""
    warnings: list = field(default_factory=list)


def heuristic_kind(query):
    """Rules used only when the model is unavailable."""
    words = query.split()
    if query.count("?") > 1 or COMPLEX_HINT.search(query):
        return "complex"
    if len(words) <= 3 and not SPECIFIC_HINT.search(query):
        return "vague"
    return "normal"


PLACEHOLDER = re.compile(r"[\[\]{}<>]|\bindia(?:n)?\b|\bspecific (?:country|region|jurisdiction)\b", re.I)


def is_invented(original, candidate):
    """True if a generated query contains a number, placeholder or foreign reference the user never wrote.
    An 8B model asked to 'improve' a short query tends to invent Act names, years and report numbers; a search for
    a fact that does not exist finds the wrong passages, so such queries are dropped (the original is still searched)."""
    new_numbers = set(re.findall(r"\d+", candidate)) - set(re.findall(r"\d+", original))
    return bool(new_numbers) or (bool(PLACEHOLDER.search(candidate)) and not PLACEHOLDER.search(original))


def _why(exc):
    return str(exc) if isinstance(exc, ValueError) else type(exc).__name__


def parse_kind(reply):
    """First of the three labels found in the reply, or None."""
    match = re.search(r"\b(vague|complex|normal)\b", (reply or "").lower())
    return match.group(1) if match else None


def parse_list(reply):
    """A JSON list of strings from the reply, tolerating code fences and extra words. Empty list if none."""
    text = (reply or "").strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except ValueError:
        return []
    return [i.strip() for i in items if isinstance(i, str) and i.strip()] if isinstance(items, list) else []


def clean_line(reply):
    line = next((ln.strip() for ln in (reply or "").splitlines() if ln.strip()), "")
    line = re.sub(r"^[\s*\"'`]*(rewritten query|query|search query)\s*:\s*", "", line, flags=re.I)  # label first
    return line.strip("\"'` *")


class QueryAnalyzer:
    def __init__(self, llm, settings):
        """`llm` needs complete(system, user, max_tokens) -> text (AnswerGenerator has it)."""
        self.llm, self.s = llm, settings

    def analyze(self, query):
        query = query.strip()
        if not self.s.query_analysis:
            return QueryPlan("normal", [query], query)
        warnings = []
        try:
            kind = parse_kind(self.llm.complete(CLASSIFY_PROMPT, query, max_tokens=8))
            if kind is None:
                raise ValueError("classifier gave no usable label")
            if kind == "normal" and len(query.split()) <= 2:
                kind = "vague"  # one or two words ("bail") can never be a specific question
        except Exception as exc:
            kind = heuristic_kind(query)
            warnings.append(f"Query classifier unavailable ({type(exc).__name__}); used simple rules: {kind}")
            log.warning(warnings[-1])
        if kind == "vague":
            return self._vague(query, warnings)
        if kind == "complex":
            return self._complex(query, warnings)
        return QueryPlan("normal", [query], query, warnings=warnings)

    def _vague(self, query, warnings):
        try:
            rewritten = clean_line(self.llm.complete(REWRITE_PROMPT, query, max_tokens=120))[:300]
            if not rewritten:
                raise ValueError("empty rewrite")
            if is_invented(query, rewritten):
                raise ValueError("the rewrite added details that are not in the question")
            # A rewrite must never lose a figure the user typed.
            lost = [n for n in re.findall(r"\d[\w-]*", query) if n.lower() not in rewritten.lower()]
            rewritten = (rewritten + " " + " ".join(lost)).strip()
        except Exception as exc:
            warnings.append(f"Query rewriting skipped ({_why(exc)}); searched the original")
            log.warning(warnings[-1])
            return QueryPlan("vague", [query], query, warnings=warnings)
        # The original is searched too, in case the rewrite drifted.
        return QueryPlan("vague", [rewritten, query], rewritten, rewritten, warnings)

    def _complex(self, query, warnings):
        try:
            subs = [s for s in parse_list(self.llm.complete(MULTI_PROMPT, query, max_tokens=300))
                    if len(s) <= 200 and not is_invented(query, s)]
            if not subs:
                raise ValueError("no usable sub-queries returned")
        except Exception as exc:
            warnings.append(f"Multi-query generation skipped ({_why(exc)}); searched the original")
            log.warning(warnings[-1])
            return QueryPlan("complex", [query], query, warnings=warnings)
        queries = list(dict.fromkeys([query, *subs[:MAX_SUB_QUERIES]]))
        # The reranker judges every candidate against the full original question.
        return QueryPlan("complex", queries, query, warnings=warnings)
