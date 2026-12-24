"""Detect parent restatements and circular assumptions before checking support."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Optional

from language import restatement_witness, synth_single_passage

Mc = Callable[[str, str], float]
_BRIDGE_EXPRESSION = re.compile(
    r"\b(if|when|whenever|once|provided that|given that|only then|thereby|therefore|"
    r"consequently|sufficient (?:to|for)|suffices? (?:to|for)|enough to|"
    r"(?:lead(?:s)? to|result(?:s)? in)|implies|imply|entails?|guarantees?|ensures?)\b",
    re.IGNORECASE,
)


def declared_domain_fact(text, parent, domain):
    """Match a complete descriptive D sentence or its positive 'rather than' clause."""

    def norm(v):
        return " ".join(v.strip().strip(".!?").casefold().split())

    value = norm(text)
    if (
        not value
        or not domain
        or restatement_witness(text, parent)
        or _BRIDGE_EXPRESSION.search(text)
    ):
        return False
    if re.search(r"\b(shall|must|should|ought to)\b", value):
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", domain):
        full = norm(sentence)
        if value == full or (
            " rather than " in full and value == full.split(" rather than ", 1)[0]
        ):
            return True
    return False


def _bridge_template(subgoals: list[str], parent_label: str) -> str:
    body = " and ".join(s.strip().rstrip(".") for s in subgoals)
    return f"If {body}, then {parent_label.strip().rstrip('.')}."


def isolate_assumptions(
    parent_label: str,
    subgoals: list[str],
    assumptions: list[str],
    theta_pass: float,
    tau_bec: float,
    domain_desc: Optional[str],
    mc: Mc,
) -> tuple[list[str], list[str], dict]:
    """Return the retained declarations, isolated declarations and reasons."""
    if not assumptions:
        return [], [], {}

    isolated: dict[str, str] = {}  # assumption -> reason

    @lru_cache(maxsize=None)
    def support(premises: tuple[str, ...]) -> float:
        if not premises and not domain_desc:
            return 0.0
        return mc(synth_single_passage([], list(premises), domain_desc), parent_label)

    # D alone cannot distinguish a useful domain link from a premise carrying P.
    # Literal restatements and conditional bridges are still identifiable.
    saturated_domain = bool(domain_desc) and support(()) >= theta_pass
    for a in assumptions:
        witness = restatement_witness(a, parent_label)
        if witness:
            isolated[a] = f"B1-literal({witness['rule']})"
        elif not saturated_domain:
            single = support((a,))
            if single >= theta_pass:
                isolated[a] = f"B1-single({single:.4f})"

    # Compare each conditional assumption with the parent implication in both directions.
    if subgoals:
        template = _bridge_template(subgoals, parent_label)
        for a in assumptions:
            if (
                a in isolated
                or declared_domain_fact(a, parent_label, domain_desc)
                or not _BRIDGE_EXPRESSION.search(a)
            ):
                continue
            fwd, rev = mc(a, template), mc(template, a)
            if min(fwd, rev) >= tau_bec:
                isolated[a] = f"B2-bridge({min(fwd, rev):.4f})"

    clean = [a for a in assumptions if a not in isolated]
    # Negative full-set scores can mask positive singleton scores and vice versa.
    # Check the actual remaining premises after singleton and bridge isolation.
    while clean and not saturated_domain and support(tuple(clean)) >= theta_pass:
        reductions = {a: support(tuple(x for x in clean if x != a)) for a in clean}
        pivotal = {a: score for a, score in reductions.items() if score < theta_pass}
        if pivotal:
            # Identify every declaration whose removal breaks support.
            for a, score in pivotal.items():
                isolated[a] = f"B1-loo({score:.4f})"
        else:
            # Multiple supporting subsets can hide one another. Locate one witness
            # by deletion in declaration order, retaining unrelated assumptions.
            witness_set = list(clean)
            while True:
                for a in witness_set:
                    reduced = [x for x in witness_set if x != a]
                    if support(tuple(reduced)) >= theta_pass:
                        witness_set = reduced
                        break
                else:
                    break
            indices = ",".join(str(assumptions.index(a) + 1) for a in witness_set)
            score = support(tuple(witness_set))
            for a in witness_set:
                isolated[a] = f"B1-coalition[{indices}]({score:.4f})"
        clean = [a for a in clean if a not in isolated]
    iso = [a for a in assumptions if a in isolated]
    return clean, iso, dict(isolated)
