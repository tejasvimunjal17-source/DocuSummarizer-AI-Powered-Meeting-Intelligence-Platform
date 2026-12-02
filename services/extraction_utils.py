"""Pure-Python helpers for Day 5 extraction (standard library only).

Grounding helpers check LLM output against the source text so invented names,
timestamps, deadlines and quotes can be detected. Similarity helpers support
careful de-duplication. normalize_deadline turns deadline wording into an ISO date
ONLY when the meeting date makes that unambiguous.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, List, Optional, Sequence, Set

# Strings an LLM often writes instead of null.
NULL_LIKE = frozenset(
    {"", "null", "none", "n/a", "na", "unknown", "unspecified", "not specified", "not mentioned",
     "not stated", "not provided", "unassigned", "tbd", "-", "--", "nobody", "no one", "undefined"}
)

_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)
_STOPWORDS = frozenset(
    {"the", "a", "an", "to", "of", "and", "for", "in", "on", "we", "will", "is", "be", "that",
     "this", "it", "by", "with", "as", "at", "are", "should", "need", "needs"}
)


# ------------------------------------------------------------- cleaning
def clean_optional(value: Any) -> Any:
    """Null-like strings become None; other strings are trimmed; non-strings unchanged."""
    if isinstance(value, str):
        stripped = value.strip()
        return None if stripped.casefold() in NULL_LIKE else stripped
    return value


def unique_casefold(values: Sequence[str]) -> List[str]:
    """Remove repeated strings (ignoring case/spacing), keeping first spelling and order."""
    seen: Set[str] = set()
    result: List[str] = []
    for value in values:
        key = " ".join(value.split()).casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def clean_string_list(value: Any) -> Any:
    """None -> [], one string -> [string]; drop blank/null-like items; remove repeats.

    Lists containing non-strings are returned unchanged so Pydantic rejects them.
    """
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if isinstance(value, (list, tuple)):
        if not all(isinstance(item, str) for item in value):
            return value
        kept = [item.strip() for item in value if item.strip().casefold() not in NULL_LIKE]
        return unique_casefold(kept)
    return value


def split_names(value: str) -> List[str]:
    """'Ines and Jonas' -> ['Ines', 'Jonas'] (used only when the whole string is not found)."""
    parts = re.split(r",|&|/|;|\band\b|\bund\b", value)
    return [p.strip() for p in parts if p.strip()]


# ------------------------------------------------------------ grounding
def normalize_for_match(text: str) -> str:
    """Lower-case, punctuation removed, single spaces (Unicode aware)."""
    return _WORD_RE.sub(" ", text.casefold()).strip()


def text_contains(normalized_haystack: str, needle: str) -> bool:
    """True if needle appears as whole words inside an already-normalized haystack."""
    normalized = normalize_for_match(needle)
    if not normalized:
        return False
    return f" {normalized} " in f" {normalized_haystack} "


def tokens_grounded(phrase: str, normalized_haystack: str) -> bool:
    """True if every meaningful word (3+ chars or a number) of phrase occurs in the source."""
    words = set(normalized_haystack.split())
    tokens = [t for t in normalize_for_match(phrase).split() if len(t) >= 3 or t.isdigit()]
    if not tokens:
        return text_contains(normalized_haystack, phrase)
    return all(t in words for t in tokens)


# ----------------------------------------------------------- similarity
def _tokens(text: str) -> Set[str]:
    return {t for t in normalize_for_match(text).split() if t not in _STOPWORDS}


def text_similarity(a: str, b: str) -> float:
    """Word-set Jaccard similarity in [0, 1] (stop-words ignored)."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0 if normalize_for_match(a) == normalize_for_match(b) else 0.0
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def shared_evidence(evidence_a: Sequence[str], evidence_b: Sequence[str], min_chars: int = 12) -> bool:
    """True if two evidence lists quote the same passage (equal or one inside the other)."""
    norm_a = [normalize_for_match(e) for e in evidence_a]
    norm_b = [normalize_for_match(e) for e in evidence_b]
    for x in norm_a:
        for y in norm_b:
            if len(x) >= min_chars and len(y) >= min_chars and (x == y or x in y or y in x):
                return True
    return False


def is_duplicate_text(
    text_a: str,
    text_b: str,
    evidence_a: Sequence[str] = (),
    evidence_b: Sequence[str] = (),
    threshold: float = 0.85,
    evidence_threshold: float = 0.6,
) -> bool:
    """Texts are duplicates if very similar, or fairly similar AND quoting the same evidence."""
    similarity = text_similarity(text_a, text_b)
    if similarity >= threshold:
        return True
    return similarity >= evidence_threshold and shared_evidence(evidence_a, evidence_b)


# ------------------------------------------------------ deadline dates
_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4,
             "saturday": 5, "sunday": 6}
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
_MONTHS.update({"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
                "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12})
_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_DAY_RE = re.compile(r"\b([a-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?\b")
_DAY_MONTH_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)? (?:of )?([a-z]{3,9})\b")


def normalize_deadline(wording: Optional[str], meeting_date: Optional[date] = None) -> Optional[str]:
    """ISO date (YYYY-MM-DD) for a deadline, or None when it cannot be determined safely.

    * A full ISO date in the wording is always accepted.
    * Everything else needs meeting_date.
    * 'today', 'tomorrow', '<weekday>' / 'this <weekday>' (next such day after the meeting),
      'March 5' / '5 March' (only if on/after the meeting date).
    * Ambiguous wording returns None: 'next <weekday>', 'before/until/after ...',
      a weekday equal to the meeting's weekday, past dates, anything unrecognized.
    """
    if not wording or not wording.strip():
        return None
    text = wording.strip().casefold()

    match = _ISO_RE.search(text)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3))).isoformat()
        except ValueError:
            return None
    if meeting_date is None or re.search(r"\b(before|until|till|after)\b", text):
        return None

    weekday_hits = [name for name in _WEEKDAYS if re.search(rf"\b{name}\b", text)]
    if len(weekday_hits) == 1:
        if re.search(r"\bnext\b", text):
            return None
        delta = (_WEEKDAYS[weekday_hits[0]] - meeting_date.weekday()) % 7
        return None if delta == 0 else (meeting_date + timedelta(days=delta)).isoformat()
    if len(weekday_hits) > 1:
        return None
    if re.search(r"\btomorrow\b", text):
        return (meeting_date + timedelta(days=1)).isoformat()
    if re.search(r"\b(today|tonight|eod|end of (the )?day)\b", text):
        return meeting_date.isoformat()

    month = day = None
    m1, m2 = _MONTH_DAY_RE.search(text), _DAY_MONTH_RE.search(text)
    if m1 and m1.group(1) in _MONTHS:
        month, day = _MONTHS[m1.group(1)], int(m1.group(2))
    elif m2 and m2.group(2) in _MONTHS:
        month, day = _MONTHS[m2.group(2)], int(m2.group(1))
    if month and day:
        try:
            candidate = date(meeting_date.year, month, day)
        except ValueError:
            return None
        return candidate.isoformat() if candidate >= meeting_date else None
    return None
