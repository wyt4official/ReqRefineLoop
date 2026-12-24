"""Text evidence for the local semantic checks."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Optional

from settings import CONFIGS

_LEXICON_PATH = CONFIGS / "optative_lexicon.json"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem.porter import PorterStemmer  # algorithmic, no corpora download

    return PorterStemmer()


def _stem(word: str) -> str:
    return _stemmer().stem(word)


@lru_cache(maxsize=1)
def _load_optative_lexicon() -> frozenset[str]:
    data = json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))
    words: set[str] = set()
    for family in data["families"].values():
        words |= {w.lower() for w in family}
    return frozenset(_stem(w) for w in words)


OPTATIVE_LEXICON: frozenset[str] = _load_optative_lexicon()


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2 or t.isdigit()]


def _content_stems(text: str) -> set[str]:
    return {_stem(t) for t in _content_tokens(text)}


def novel_content(subgoal: str, parent_label: str) -> int:
    sub = _content_stems(subgoal)
    par = _content_stems(parent_label)
    return len(sub - par - OPTATIVE_LEXICON)


def _literal(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(" .")


def restatement_witness(subgoal: str, parent_label: str) -> dict | None:
    parent, child = _literal(parent_label or ""), _literal(subgoal)
    if not parent:
        return None
    rule, removed = None, None
    if child in {parent, "ensure " + parent, "ensure all " + parent}:
        rule = "literal_parent_or_ensure_prefix"
    # Keep quoted text (e.g. UI labels) and multi-modal sentences out of this
    # shortcut: removing a word there could change a required string or scope.
    elif (
        not re.search(r'["“”‘’`]|(?<![a-z])\x27|\x27(?![a-z])', parent + " " + child)
        and parent.count(" shall ") == 1
    ):
        for anchor in (" shall ", " shall be "):
            if anchor not in parent:
                continue
            for modifier in ("effectively", "properly", "successfully"):
                if child == parent.replace(anchor, anchor + modifier + " ", 1):
                    rule, removed = "empty_intensifier", modifier
                    break
            if rule:
                break
    if rule is None:
        return None
    return {"rule": rule, "parent": parent_label, "subgoal": subgoal, "removed_text": removed}


_WORDS = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and or as at the to of for in by be being is shall must should on with that each from when if then into are between".split()
)
_ANAPHOR = re.compile(
    r"\b(?:the|these|those) (identified|selected|retrieved|extracted|fetched|calculated|located|detected|assigned|verified)\b",
    re.I,
)


def terms(text):
    return {
        re.sub(r"(?:ing|ed|s)$", "", re.sub(r"i(?:ed|es)$", "y", w)) if len(w) > 4 else w
        for w in _WORDS.findall(text.lower())
        if w not in _STOP
    }


def unbound(remaining, clean, domain):
    # Only use the *remaining* text. A missing antecedent is a reason to abstain.
    refs = []
    for index, t in enumerate(remaining):
        for m in _ANAPHOR.finditer(t):
            other = " ".join(
                [domain or "", *clean, *remaining[:index], *remaining[index + 1 :], t[: m.start()]]
            )
            if not terms(m[1]) & terms(other):
                refs.append(dict(child=index, phrase=m[0], span=list(m.span())))
        # A demonstrative without a surviving nominal source is unresolved.
        # Never inspect the omitted term or use the goal as its antecedent.
        for m in re.finditer(r"\b(?:these|those)\s+(?:[a-z]+(?:ed|en)\s+)?([a-z]+s)\b", t, re.I):
            other = " ".join(
                [domain or "", *clean, *remaining[:index], *remaining[index + 1 :], t[: m.start()]]
            )
            if not terms(m[1]) & terms(other):
                refs.append(dict(child=index, phrase=m[0], span=list(m.span())))
    return refs


def synth_single_passage(
    subgoals: list[str], assumptions: list[str], domain_desc: str | None = None
) -> str:
    """Read the subgoals and their assumptions against the domain background."""
    parts: list[str] = []
    if domain_desc:
        parts.append(domain_desc.strip())
    parts += [s.strip().rstrip(".") + "." for s in subgoals]
    parts += ["Assume that " + a.strip().rstrip(".") + "." for a in assumptions]
    return " ".join(parts)


def contextualize(domain_desc: Optional[str], s: str) -> str:
    """Prepend the domain only to the premise of a consistency check."""
    if not domain_desc:
        return s
    return f"{domain_desc.strip()} {s}"
