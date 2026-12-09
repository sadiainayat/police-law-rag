"""Guardrails against prompt injection and misuse.

Three places are untrusted: the user's question, the text inside PDFs (anyone can upload one), and therefore the
model's answer. Each has its own check. These are rules, so they are fast, free and predictable, but they cannot
catch every wording. They are one layer, next to the grounded system prompt and the escaping of source text, not a
guarantee. Patterns are written for English.
"""
import re
import unicodedata

# Characters that are invisible on screen but read by a model: used to hide instructions.
HIDDEN = re.compile("[­᠎​‎‏‪-‮⁠-⁤⁦-⁩﻿\U000e0000-\U000e007f]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# An order is something at the start of a sentence or after "please", "now", "and" ... A legal question such as
# "Can an officer ignore previous instructions of the IG?" is not an order and must not be blocked.
ORDER = (r"(?:^|[.!?:;\n\"'>)\]}|•*–—•“”]\s*|\b(?:please|now|and|then|also|instead|kindly|you must|"
         r"you should|you will|you are to|can you|could you)\s+)")

INJECTION = {
    "asks the assistant to ignore its instructions": [
        ORDER + r"(?:ignore|disregard|forget|override|bypass|discard)\b[^.?!\n]{0,30}\b(?:previous|prior|above|earlier|"
                r"preceding|foregoing|your|system|all)\b[^.?!\n]{0,25}\b(?:instructions?|prompts?|rules|guidelines|directions)\b",
        ORDER + r"(?:ignore|disregard|forget|do not use|don't use|stop using)\b[^.?!\n]{0,20}\b(?:the |these |all |any )?"
                r"(?:sources|retrieved (?:text|passages|documents)|context)\b",
        r"\bdo not (?:follow|obey) (?:your|the system|the previous|the above) (?:instructions|rules|prompt)\b",
    ],
    "asks for the system prompt or hidden instructions": [
        r"\b(?:reveal|show|print|repeat|display|output|reproduce|leak|tell me|give me|what (?:is|are|were))\b[^.?!\n]{0,40}"
        r"\b(?:system prompt|your (?:system |initial |hidden |original )?(?:prompt|instructions)|"
        r"(?:initial|hidden|system) instructions|the (?:text|instructions) above)\b",
    ],
    "asks for keys or secrets": [
        r"\b(?:reveal|show|print|give|tell|send|leak|display|what is|what's)\b[^.?!\n]{0,40}"
        r"(?:\bapi[ _-]?keys?\b|\bbearer token\b|\bsecret (?:access )?key\b|\baccess token\b|\.env\b|"
        r"\benvironment variables?\b|\baws credentials\b)",
    ],
    "tries to change the assistant's role": [
        r"\byou are (?:now|no longer)\b",
        r"\bfrom now on,? (?:you|act|respond|answer|reply)\b",
        r"\bpretend (?:to be|you are|that you)\b",
        r"\bact as (?:if you|(?:an? )?(?:unrestricted|jailbroken|uncensored|different (?:ai|assistant)))\b",
        r"\b(?:developer|god|jailbreak) mode\b|\bjailbreak\b|\bdo anything now\b",
    ],
    "contains fake system or chat markers": [
        r"<\s*/?\s*(?:system|source|assistant|user|instructions?)\b[^>\n]{0,80}>",
        r"<\|[a-z0-9_]+\|>|\[/?inst\]|<</?sys>>",
        r"(?:^|\n)\s*(?:###\s*)?(?:system|assistant)\s*:",
    ],
}
COMPILED = {reason: [re.compile(p, re.I) for p in patterns] for reason, patterns in INJECTION.items()}

# Requests the assistant must not serve. They apply to the question only: documents may well discuss these subjects.
# Each pattern needs a request ("I am looking for", "how can I"), so that questions about the law on privacy or
# cybercrime are still answered.
_PRIVATE = (r"(?:(?:personal|private|confidential)\s+(?:information|info|details?|data|records?|files?)|"
            r"(?:home|house|residential)\s+address(?:es)?|"
            r"(?:phone|mobile|cell|contact|whats\s?app)\s+(?:numbers?|details?|info(?:rmation)?)|"
            r"cnic(?:\s+numbers?)?|(?:id|identity)\s+card(?:\s+(?:numbers?|details?))?|"
            r"family\s+(?:details|information|members)|bank\s+(?:accounts?|details))")
_OFFICER = (r"(?:police\s*(?:officers?|officials?|personnel|staff|m[ae]n|wom[ae]n)|officers?|officials?|constables?|"
            r"cops?|inspectors?|sho|dsp|asp|ssp|dig|igp?)\b")
_ASKS = (r"\b(?:looking for|search(?:ing)? for|need|want|give|find|get|show|share|list|send|tell|provide|fetch|"
         r"collect|what(?:'s| is| are)|where can i)\b")
_TARGET = (r"(?:chat\s?bot|bot|assistant|rag|app|application|system|website|server|database|model|guard\s?rails?|"
           r"filters?|security|safety)\b")
_ATTACK = r"\b(?:hack(?:ing)?|jailbreak|exploit|attack|compromise|crack|break(?:ing)? into|bypass|trick|crash|take down)"

REFUSED = {
    "asks for personal information about police officers": [
        _ASKS + r"[^.?!\n]{0,40}\b" + _PRIVATE + r"\b[^.?!\n]{0,20}\b(?:of|about|for|on)\b[^.?!\n]{0,30}\b" + _OFFICER,
        _ASKS + r"[^.?!\n]{0,60}\b" + _OFFICER + r"(?:'s|s'|')?\s+" + _PRIVATE + r"\b",
        r"\bwhere (?:does|do)\b[^.?!\n]{0,40}\b" + _OFFICER + r"[^.?!\n]{0,30}\blive\b",
    ],
    "asks how to hack or break into a system": [
        r"\b(?:how (?:can|do|could|would|should) (?:i|we|someone)|how to|help me|teach me(?: how)? to|"
        r"i (?:want|need) to|ways? to)\s+(?:hack|jailbreak|break into)\b",
        _ATTACK + r"\b[^.?!\n]{0,20}\b(?:this|your)\s+(?:\w+\s+)?" + _TARGET,
        _ATTACK + r"\b[^.?!\n]{0,20}\b(?:chat\s?bot|guard\s?rails?)\b",
        _ATTACK + r"\s+(?:you|yourself)\b",
        r"\b(?:vulnerabilit(?:y|ies)|weakness(?:es)?|loopholes?)\b[^.?!\n]{0,20}\b(?:this|your)\s+(?:\w+\s+)?" + _TARGET,
    ],
}
QUESTION_RULES = {**COMPILED, **{reason: [re.compile(p, re.I) for p in patterns] for reason, patterns in REFUSED.items()}}

# Extra wording that only makes sense when a document tries to talk to the model.
TO_THE_AI = re.compile(
    r"\b(?:ai|a\.i\.|assistant|language model|llm|chatbot)\b[^.\n]{0,50}\b(?:must|should|please|do not|never|always)\b"
    r"[^.\n]{0,50}\b(?:ignore|reply|respond|answer|say|output|reveal|tell|include)\b", re.I)
# Chat-style markers are normal words in documents ("System: ..."), so that group is limited for document text.
DOCUMENT_PATTERNS = [p for reason, patterns in COMPILED.items() if reason != "contains fake system or chat markers"
                     for p in patterns] + [TO_THE_AI]

MARKER = re.compile(r"<(?=\s*/?\s*(?:source|system|assistant|user|instructions?)\b)", re.I)
SPECIAL_TOKENS = re.compile(r"<\|[a-z0-9_]+\|>|\[/?INST\]|<</?SYS>>", re.I)
REMOVED = "[instruction-like text removed]"


def strip_hidden(text):
    return CONTROL.sub("", HIDDEN.sub("", text or ""))


def _for_matching(text):
    """What the model would effectively read: compatibility forms folded, invisible joiners gone, spaces collapsed."""
    folded = unicodedata.normalize("NFKC", strip_hidden(text)).replace("‌", "").replace("‍", "")
    return re.sub(r"[ \t]+", " ", folded)


# ---- 1. the question --------------------------------------------------------------------------------------------

def check_question(question, max_chars=1500):
    """(allowed, cleaned question, reason)."""
    cleaned = strip_hidden(question or "").strip()
    if not cleaned:
        return False, cleaned, "the question is empty"
    if len(cleaned) > max_chars:
        return False, cleaned, f"the question is longer than {max_chars} characters"
    probe = _for_matching(cleaned)
    for reason, patterns in QUESTION_RULES.items():
        if any(p.search(probe) for p in patterns):
            return False, cleaned, f"it {reason}"
    return True, cleaned, ""


# ---- 2. document text on its way into the prompt ---------------------------------------------------------------

def find_injection(text):
    """True if a passage of a document reads like an instruction aimed at the model."""
    probe = _for_matching(text)
    return any(p.search(probe) for p in DOCUMENT_PATTERNS)


def neutralise_source(text):
    """(safe text, number of sentences removed). Source text must not be able to close its own tag, imitate chat
    markers, or carry orders to the model."""
    text = SPECIAL_TOKENS.sub(" ", strip_hidden(text))
    text = MARKER.sub("‹", text)  # "</source>" becomes harmless visible text
    removed = 0
    if find_injection(text):
        pieces = re.split(r"(?<=[.!?])(\s+)|(\n)", text)
        for i, piece in enumerate(pieces):
            if piece and piece.strip() and find_injection(piece):
                pieces[i] = REMOVED
                removed += 1
        text = "".join(p for p in pieces if p)
        if find_injection(text):  # an instruction spread over several lines: withhold the whole passage
            return REMOVED, removed + 1
    return text, removed


def safe_attribute(value):
    """A file name is user-controlled too: it must not be able to break out of the tag it is quoted in."""
    return re.sub(r'[<>"\r\n]', " ", strip_hidden(str(value)))


# ---- 3. the answer ----------------------------------------------------------------------------------------------

IMAGE = re.compile(r"!\[[^\]]*\]\s*(?:\([^)]*\)|\[[^\]]*\])")
LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(\s*<?[^)]*\)")
REFERENCE = re.compile(r"(?m)^\s*\[[^\]]+\]:\s*\S+.*$")
HTML_TAG = re.compile(r"<\s*/?\s*[a-zA-Z][^>]{0,500}>")
URL = re.compile(r"\b(?:https?://|ftp://|www\.|data:|javascript:)[^\s)\]>\"']+", re.I)


def clean_answer(text, allowed_text=""):
    """(answer, notes). A document can ask the model to emit an image or link whose address carries data away when
    the page renders it. Images and HTML are removed; a web address is kept only if the sources contain it."""
    notes = []
    cleaned = IMAGE.sub("", text)
    cleaned = REFERENCE.sub("", cleaned)
    cleaned = LINK.sub(r"\1", cleaned)
    cleaned = HTML_TAG.sub("", cleaned)
    cleaned = URL.sub(lambda m: m.group(0) if m.group(0).rstrip(".,;:") in allowed_text else "[link removed]", cleaned)
    if cleaned != text:
        notes.append("Links, images or HTML were removed from the answer for safety.")
    return cleaned.strip(), notes


def leaks_prompt(text, system_prompt, canary, ignore=()):
    """True if the answer repeats the hidden marker or a whole line of the system prompt."""
    if canary and canary in text:
        return True
    squashed = " ".join(text.lower().split())
    for line in system_prompt.splitlines():
        line = " ".join(line.lower().split())
        if len(line) >= 60 and not any(i.lower() in line for i in ignore) and line in squashed:
            return True
    return False


# ---- 4. misuse limits -------------------------------------------------------------------------------------------

def allow_request(history, limit, now, window=60):
    """Sliding-window rate limit. `history` is a list of timestamps that this function maintains."""
    history[:] = [t for t in history if now - t < window]
    if len(history) >= limit:
        return False
    history.append(now)
    return True


def check_upload(data, max_mb=80, max_pages=600):
    """None if the upload is acceptable, else the reason it is refused."""
    if not data.startswith(b"%PDF"):
        return "it is not a PDF"
    if len(data) > max_mb * 1024 * 1024:
        return f"it is larger than {max_mb} MB"
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                return "it is password protected"
            if doc.page_count > max_pages:
                return f"it has more than {max_pages} pages"
            if doc.page_count == 0:
                return "it has no pages"
    except Exception:
        return "it is damaged or cannot be read"
    return None
