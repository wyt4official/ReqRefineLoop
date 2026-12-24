"""Check bounded supply against a wider demand in an AND refinement."""

import re

import checker
from settings import LIMITS, PROMPTS

_SUPPLY = re.compile(
    r"\b(?:stor(?:e[ds]?|ing)|retain(?:s|ed|ing)?|keep(?:s|ing)?|kept|hold(?:s|ing)?|held|"
    r"maintain(?:s|ed|ing)?|availab(?:le|ility)|capacit(?:y|ies)|reserv(?:e[ds]?|ing)|"
    r"provid(?:e[ds]?|ing)|supply|supplied|supplies|handle[ds]?|process(?:es|ed|ing)?)\b"
)
_UNIT = r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|cycles?|units?|slots?|items?|requests?)"
_LIMIT = re.compile(
    r"\b(?:limited|finite|bounded|maximum|fixed number|at most|no more than|up to|"
    r"only (?:a |the )?(?:last|past|previous|fixed)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|several|a few)\s+" + _UNIT + r")\b"
)
_WIDE = re.compile(
    r"\b(?:arbitrary|any|every|all|unlimited|unrestricted|unbounded|indefinite)\s+"
    r"(?:(?:requested|given|past|historical|time|date|available)\s+){0,2}"
    r"(?:periods?|intervals?|windows?|ranges?|times?|dates?|amounts?|quantities|volume|duration|"
    + _UNIT
    + r")\b"
    r"|\b(?:indefinitely|permanently|without limit|on demand|at all times)\b"
)


def scan(ctx, children, premises):
    flags = {i: t for i, t in children.items() if _WIDE.search(t.casefold())}
    facts = {
        "domain": ctx["domain"],
        **{f"a{i}": x for i, x in enumerate(premises)},
    }
    sources = {
        k: v
        for k, v in facts.items()
        if any(_LIMIT.search(s) and _SUPPLY.search(s) for s in re.split(r"[.;!?\n]+", v.casefold()))
    }
    return flags, sources


def classify(flags, sources, q):
    sid, owner = q.get("id"), q.get("source")
    if not (isinstance(sid, str) and sid in flags and isinstance(owner, str) and owner in sources):
        return "Unknown"
    if not (
        checker.anchored(q.get("duty"), flags[sid])
        and checker.anchored(q.get("bound"), sources[owner])
        and _WIDE.search(q["duty"].casefold())
        and _LIMIT.search(q["bound"].casefold())
        and checker.text(q.get("reason"))
    ):
        return "Unknown"
    values = [
        q.get(k) for k in ("same_resource", "same_conditions", "hard_limit", "requires_excess")
    ]
    if (
        all(x is True for x in values)
        and q.get("status") == "conflict"
        and checker.text(q.get("example"))
    ):
        return "Fail"
    if all(type(x) is bool for x in values) and not all(values) and q.get("status") == "compatible":
        return "Pass"
    return "Unknown"


def review(ctx, children, premises, cs, io):
    if cs["final_verdict"] not in ("Pass", "Unknown"):
        return
    flags, sources = scan(ctx, children, premises)
    if not flags or not sources:
        return
    q = checker.asked(
        io,
        PROMPTS["checking"]["resource"],
        dict(
            parent=ctx["parent_text"],
            domain=ctx["domain"],
            children=children,
            flagged=list(flags),
            retained=premises,
            sources=sources,
        ),
        LIMITS["resource"],
    )
    outcome = classify(flags, sources, q)
    if outcome == "Fail":
        sid, owner = q["id"], q["source"]
        cs["defect_ids"] = sorted(set(cs["defect_ids"]) | {sid})
        cs["conflict_pairs"].append(
            dict(
                ids=[sid, owner],
                left=children[sid],
                right=sources[owner],
                scores=[],
                opposite=False,
                analysis=q,
                status=outcome,
            )
        )
        cs["source_span"].append([q["duty"], q["bound"]])
        cs.update(
            final_verdict="Fail",
            evidence_status="confirmed_defect",
            decision_reason="confirmed incompatible demand and supply",
            counterexample=q["example"] + " " + q["reason"],
        )
    elif outcome == "Unknown" and cs["final_verdict"] == "Pass":
        cs.update(
            final_verdict="Unknown",
            evidence_status="unresolved",
            decision_reason="scope of the bounded resource remains unclear",
        )
