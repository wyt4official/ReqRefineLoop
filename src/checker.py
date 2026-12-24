"""Evaluate consistency, sufficiency, non-triviality and minimality."""

import json
import math
import re
from itertools import combinations

from common import BudgetError, ModelError
from language import (
    OPTATIVE_LEXICON,
    _content_stems,
    contextualize,
    novel_content,
    restatement_witness,
    synth_single_passage,
    terms,
    unbound,
)
from settings import (
    CONFLICT_THRESHOLD,
    EQUIVALENCE_THRESHOLD,
    LIMITS,
    PROMPTS,
    THRESHOLDS,
    theta_pass,
)

WHOLE_PASS = THRESHOLDS["whole_parent"]  # Only the whole parent is subject to this cutoff.
VALID = {"supported", "missing", "uncertain"}

CHECKS = PROMPTS["checking"]


def require(valid, message):
    if not valid:
        raise ModelError("hybrid: " + message)


def unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate key")
    return dict(pairs)


def text(x):
    return isinstance(x, str) and bool(x.strip())


def anchored(span, source):
    return text(span) and span in source


def anchored_obligation(row, parent):
    """A quoted subject is not by itself evidence of an obligation."""
    span = row.get("source_span")
    if not anchored(span, parent) or not terms(span):
        return False
    actor = row.get("actor")
    if anchored(actor, parent) and terms(span) <= terms(actor):
        return False
    before = re.split(r"\b(?:shall|must|should|will)\b", parent, flags=re.I, maxsplit=1)
    return not (len(before) == 2 and span in before[0] and span not in before[1])


def asked(io, prompt, data, limit=LIMITS["analysis"]):
    content = (
        prompt
        + CHECKS["input_separator"]
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    raw, key = io.call(
        "qwen", dict(messages=[dict(role="user", content=content)], max_tokens=limit)
    )
    require(text(raw), "empty language model output")
    try:
        parsed = json.loads(
            re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I),
            object_pairs_hook=unique,
        )
    except ValueError as exc:
        raise ModelError(f"hybrid: invalid JSON {key}") from exc
    require(isinstance(parsed, dict), "non-object response")
    return parsed


def extract(ctx, io):
    """Run once per parent before inspecting candidates. Only source spans become checking claims."""
    parent = ctx["parent_text"]
    response = asked(io, CHECKS["extract"], dict(parent=parent, domain=ctx["domain"]))
    rows = response.get("obligations")
    require(isinstance(rows, list) and rows, "empty obligations")
    result = []
    for i, row in enumerate(rows, 1):
        require(
            isinstance(row, dict) and anchored_obligation(row, parent),
            "unanchored or subject-only obligation",
        )
        typ = row.get("obligation_type")
        require(typ in ("outcome", "constraint", "dependency"), "obligation type")
        # Never forward Qwen's paraphrase as a requirement, even when other fields are anchored.
        parts = {
            k: row[k] if anchored(row.get(k), parent) else ""
            for k in (
                "actor",
                "action",
                "object",
                "condition",
                "scope",
                "expected_outcome",
                "dependency",
            )
        }
        result.append(
            dict(
                obligation_id=f"o{i}",
                source_span=row["source_span"],
                obligation_type=typ,
                **parts,
            )
        )
    return result


def measured(io, kind, left, right):
    value, _ = io.call(kind, [left, right])
    if kind == "nli":
        require(
            isinstance(value, dict) and {"entailment", "contradiction"} <= set(value), "NLI missing"
        )
    for number in value.values() if kind == "nli" else [value]:
        require(
            type(number) in (float, int) and math.isfinite(number) and 0 <= number <= 1, "score"
        )
    return value


def evidence(c, dimension, verdict, reason, **values):
    row = dict(
        candidate_id=c["candidate_id"],
        dimension=dimension,
        applicable=verdict != "NA",
        executed=verdict not in ("NA", "Blocked"),
        source_span=[],
        supporting_subgoal_ids=[],
        missing_obligation_ids=[],
        supported_obligation_ids=[],
        conflict_pairs=[],
        counterexample="",
        defect_ids=[],
        redundant_ids=[],
        related_ids=[],
        evidence_status={
            "Fail": "confirmed_defect",
            "Pass": "corroborated",
            "Unknown": "unresolved",
            "NA": "not_applicable",
            "Blocked": "not_executed",
            "Error": "technical_error",
        }[verdict],
        final_verdict=verdict,
        decision_reason=reason,
    )
    row.update(values)
    return row


def opposite(a, b):
    def normalize(x):
        return " ".join(x.lower().strip(" .").split())

    a, b = normalize(a), normalize(b)
    for x, y in ((a, b), (b, a)):
        for modal in (" shall ", " must "):
            if x.count(modal) == 1 and " not " not in x and x.replace(modal, modal + "not ") == y:
                return True
        for positive, negative in (
            (" allow ", " prohibit "),
            (" permit ", " forbid "),
            (" allow ", " forbid "),
            (" permit ", " prohibit "),
        ):
            if x.count(positive) == 1 and x.replace(positive, negative) == y:
                return True
    return False


def consistency(ctx, c, children, premises, io):
    if c["refinement_type"] == "OR":
        return evidence(c, "C", "NA", "alternative siblings do not co-occur")
    risks, defects = [], []
    local = list(children.items()) + [(f"a{i}", v) for i, v in enumerate(premises)]
    for (i, a), (j, b) in combinations(local, 2):
        if a == b:
            continue
        scores = [
            measured(io, "nli", contextualize(ctx["domain"], p), h)["contradiction"]
            for p, h in ((a, b), (b, a))
        ]
        literal = opposite(a, b)
        if max(scores) < CONFLICT_THRESHOLD and not literal:
            continue
        data = dict(domain=ctx["domain"], left=a, right=b)
        q = asked(io, CHECKS["conflict"], data, LIMITS["conflict"])
        flags = [
            q.get(k) for k in ("same_actor", "same_object", "same_condition", "same_time_state")
        ]
        anchored_pair = (
            anchored(q.get("left"), a) and anchored(q.get("right"), b) and text(q.get("reason"))
        )
        status = "Unknown"
        if anchored_pair and all(x is True for x in flags) and q.get("impossible") is True:
            if literal or min(scores) >= CONFLICT_THRESHOLD:
                status = "Fail"
                defects.extend(s for s in (i, j) if s in children)
        elif (
            anchored_pair
            and not literal
            and q.get("impossible") is False
            and all(type(x) is bool for x in flags)
        ):
            status = "Pass"
        risks.append(
            dict(
                ids=[i, j],
                left=a,
                right=b,
                scores=scores,
                opposite=literal,
                analysis=q,
                status=status,
            )
        )
    verdict = aggregate([r["status"] for r in risks])
    return evidence(
        c,
        "C",
        verdict,
        "coexistence checked on flagged pairs" if risks else "no pair alarm",
        conflict_pairs=risks,
        defect_ids=sorted(set(defects)),
        source_span=[[r["left"], r["right"]] for r in risks],
        counterexample=" ".join(r["analysis"]["reason"] for r in risks if r["status"] == "Fail"),
    )


def aggregate(xs):
    return "Fail" if "Fail" in xs else "Unknown" if "Unknown" in xs else "Pass"


def keyed(rows, keys, label):
    require(
        isinstance(rows, list)
        and len(rows) == len(keys)
        and all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows)
        and {r["id"] for r in rows} == set(keys),
        label,
    )
    return {r["id"]: r for r in rows}


def counterexample_links(example, span):
    """Reject a floating explanation. A shared meaningful anchor is necessary, never sufficient."""
    weak = _content_stems(
        "the an and or of by if is are to will shall must can should may be been "
        "in it at on through with for from this that these those as when then system "
        "device user service must required its without under each other more during"
    )
    return sorted((_content_stems(example) & _content_stems(span)) - OPTATIVE_LEXICON - weak)


def verify_counterexample(ctx, children, premises, claims, scenario, io):
    """A single fresh-context review. No verdict, plan, removed duty or original rationale."""
    data = dict(
        parent=ctx["parent_text"],
        domain=ctx["domain"],
        premises=premises,
        duties=children,
        obligations=claims,
        counterexample=scenario,
    )
    q = asked(io, CHECKS["verify_counterexample"], data)
    duties, gaps = q.get("duties"), q.get("gaps")
    flags = ("premises_compatible", "consistent", "no_extra_constraints")
    require(
        isinstance(duties, list)
        and isinstance(gaps, list)
        and all(
            isinstance(z, dict) and isinstance(z.get("id"), str) and isinstance(z.get("quote"), str)
            for z in duties + gaps
        )
        and all(z.get("status") in ("holds", "violated", "unknown") for z in duties)
        and all(k in q and (type(q[k]) is bool or q[k] is None) for k in flags),
        "counterexample schema",
    )
    reasons = [k for k in flags if q[k] is not True]
    if len(duties) != len(children) or {z["id"] for z in duties} != set(children):
        reasons.append("incomplete duty alignment")
    if any(z["status"] != "holds" or not anchored(z["quote"], scenario) for z in duties):
        reasons.append("joint satisfaction not witnessed")
    if (
        not gaps
        or len({z["id"] for z in gaps}) != len(gaps)
        or any(
            z["id"] not in claims
            or not anchored(z["quote"], scenario)
            or not counterexample_links(z["quote"], claims[z["id"]])
            for z in gaps
        )
    ):
        reasons.append("unverified parent gap")
    approved = [z["id"] for z in gaps] if not reasons else []
    return dict(verified_ids=approved, rejected_reasons=reasons)


def analyze(
    ctx,
    children,
    premises,
    obs,
    bindings,
    io,
    *,
    reduced=False,
    alternative=False,
    restoration=None,
):
    parent, domain = ctx["parent_text"], ctx["domain"]
    data = dict(
        parent=parent,
        domain=domain,
        premises=premises,
        duties=children,
        relation="OR: one alternative" if alternative else "AND: jointly",
        obligations=obs,
        bindings=bindings,
    )
    prompt = CHECKS["coverage"]
    if not reduced:
        prompt += "\n" + CHECKS["novelty"]
    q = asked(io, prompt, data)
    rows = keyed(q.get("coverage"), obs, "obligation alignment")
    gaps = q.get("gap_ids", [])
    require(isinstance(gaps, list) and all(type(k) is str and k in obs for k in gaps), "gap ids")
    require(q.get("joint") in tuple(VALID) and text(q.get("reason")), "joint evidence")
    example = q.get("counterexample", "")
    require(isinstance(example, str), "counterexample")

    def score(terms_, claim, facts=premises):
        passage = synth_single_passage(list(terms_), facts, domain)
        return measured(io, "mc", passage, claim) if passage.strip() else 0.0

    whole = score(children.values(), parent)
    base = score([], parent)
    background = score([], parent, [])
    matched, supported, missed, signals = {}, [], [], {}
    rejected_quotes = []
    implicated = q.get("implicated", [])
    require(isinstance(implicated, list), "implicated")
    linked = []
    for ref in implicated:
        require(
            isinstance(ref, dict) and type(ref.get("id")) is str and ref["id"] in children, "gap id"
        )
        if anchored(ref.get("quote"), children[ref["id"]]):
            linked.append(ref["id"])
        else:
            rejected_quotes.append(ref["id"])
    for oid, span in obs.items():
        row = rows[oid]
        require(
            row.get("status") in tuple(VALID) and isinstance(row.get("support"), list), "coverage"
        )
        ids = []
        for ref in row["support"]:
            require(
                isinstance(ref, dict) and type(ref.get("id")) is str and ref["id"] in children,
                "foreign support id",
            )
            if anchored(ref.get("quote"), children[ref["id"]]):
                ids.append(ref["id"])
            else:
                rejected_quotes.append(ref["id"])
        matched[oid] = ids
        value, prior = score(children.values(), span), score([], span)
        signals[oid] = dict(value=value, prior=prior)
        if row["status"] == "supported" and ids and value > prior:
            supported.append(oid)
        elif row["status"] == "missing":
            missed.append(oid)
    # A gap needs a concrete counterexample, an anchored missing duty, and a separate
    # observable gap (a lost predicate/argument or missing matched support). A positive
    # contrast alone never establishes sufficiency. A joint-only gap needs an affected id.
    possible = set(gaps) | set(missed)
    available = terms(" ".join([*children.values(), *premises]))
    links = {i: counterexample_links(example, span) for i, span in obs.items() if i in possible}
    eligible = [i for i in obs if links.get(i) and not rejected_quotes and q["joint"] == "missing"]
    if reduced:
        require(restoration is not None, "missing restoration context")
        full, removed = restoration
        eligible = [
            i
            for i in eligible
            if i in full["supported"]
            and removed in full["matched"][i]
            and full["signals"][i]["value"] > signals[i]["value"]
        ]
        if unbound(list(children.values()), premises, domain):
            eligible = []
    else:
        eligible = [
            i
            for i in eligible
            if terms(obs[i]) - available or signals[i]["value"] <= signals[i]["prior"]
        ]
    review = None
    if eligible:
        review = verify_counterexample(
            ctx, children, premises, {i: obs[i] for i in eligible}, example, io
        )
    missing = review["verified_ids"] if review else []
    clear = (
        q["joint"] == "supported"
        and not possible
        and not text(example)
        and not rejected_quotes
        and len(supported) == len(obs)
        and whole >= WHOLE_PASS
        and whole > base
        and background < theta_pass(domain)
    )
    result = "Fail" if missing else "Pass" if clear else "Unknown"
    return dict(
        verdict=result,
        duties=list(children),
        premises=list(premises),
        whole=whole,
        base=base,
        domain_only=background,
        signals=signals,
        matched=matched,
        supported=[i for i in supported if i not in missing],
        missing=missing,
        joint=q["joint"],
        reason=q["reason"],
        counterexample=example if missing else "",
        proposed_counterexample=example,
        counterexample_review=review,
        novelty=q.get("novelty"),
        coverage=rows,
        gap_ids=gaps,
        gap_kind=q.get("gap_kind"),
        related_ids=sorted(set(linked)),
        rejected_quotes=rejected_quotes,
        counterexample_links=links,
    )


def novelty(ctx, c, children, scopes, io):
    parent, details = ctx["parent_text"], {}
    for group in scopes:
        entries = keyed(group["novelty"], group["duties"], "novelty alignment")
        for sid in group["duties"]:
            s, q = children[sid], entries[sid]
            require(
                q.get("kind") in ("added", "repeat", "uncertain")
                and isinstance(q.get("quote"), str)
                and isinstance(q.get("duty"), str),
                "malformed novelty",
            )
            valid_quote = anchored(q["quote"], s)
            witness = restatement_witness(s, parent)
            scores = [
                measured(io, "nli", a, b)["entailment"] for a, b in ((s, parent), (parent, s))
            ]
            equivalent = min(scores) >= EQUIVALENCE_THRESHOLD
            extra = novel_content(s, parent)
            attribution = (terms(q["quote"]) - terms(parent)) & terms(q["duty"])
            distinct = bool(extra and attribution) or (
                not equivalent
                and bool(terms(parent) - terms(s))
                and bool(terms(q["quote"]) & terms(q["duty"]))
            )
            if witness or (valid_quote and equivalent and q["kind"] == "repeat"):
                status = "Fail"
            elif valid_quote and q["kind"] == "added" and distinct and text(q["duty"]):
                status = "Pass"
            else:
                status = "Unknown"
            details[sid] = dict(
                status=status,
                scores=scores,
                novel_content=extra,
                witness=witness,
                analysis=q,
                anchored=valid_quote,
            )
    failed = [i for i, z in details.items() if z["status"] == "Fail"]
    verdict = aggregate([z["status"] for z in details.values()])
    return evidence(
        c,
        "N",
        verdict,
        "text witnesses and bidirectional entailment with duty attribution",
        defect_ids=failed,
        details=details,
        source_span=[children[i] for i in failed],
    )


def minimality(ctx, c, children, obs, bindings, scope, io, consistency_result):
    if c["refinement_type"] == "OR":
        return evidence(c, "M", "NA", "no deletion test for alternatives")
    if scope["verdict"] != "Pass" or consistency_result != "Pass":
        return evidence(c, "M", "Blocked", "requires supported, consistent full scope")
    # Compare each deletion with the original full set under the same premises.
    trials, redundant = [], []
    for removed in children:
        reduced = {k: v for k, v in children.items() if k != removed}
        reduced_set = analyze(
            ctx,
            reduced,
            scope["premises"],
            obs,
            bindings,
            io,
            reduced=True,
            restoration=(scope, removed),
        )
        refs = unbound(list(reduced.values()), scope["premises"], ctx["domain"])
        # Only the separate counterexample review can establish a missing obligation.
        # Matching words or a lower support score alone cannot restore a vetoed claim.
        restored = reduced_set["missing"]
        if not refs and reduced_set["verdict"] == "Pass":
            state = "redundant"
            redundant.append(removed)
        elif not refs and restored and reduced_set["joint"] == "missing":
            state = "necessary"
        else:
            state = "unknown"
        trials.append(
            dict(
                removed=removed,
                remaining=reduced_set,
                status=state,
                unresolved_references=refs,
                restored=restored,
            )
        )
    verdict = (
        "Fail"
        if redundant
        else "Pass" if all(t["status"] == "necessary" for t in trials) else "Unknown"
    )
    related = []
    if redundant:
        first = next(t for t in trials if t["removed"] == redundant[0])
        overlap = [
            i
            for k, ids in scope["matched"].items()
            if redundant[0] in ids
            for i in first["remaining"]["matched"][k]
        ]
        related = sorted(set(overlap)) if len(children) > 2 else first["remaining"]["duties"]
    return evidence(
        c,
        "M",
        verdict,
        "frozen premises, removal and restored obligation support",
        redundant_ids=redundant,
        defect_ids=redundant,
        related_ids=related,
        trials=trials,
        source_span=[children[i] for i in redundant],
        counterexample=" ".join(
            f"Without {s}, the remaining set still supports all obligations." for s in redundant
        ),
    )


def _report(rows, premises):
    return dict(
        premises=premises,
        verdicts={r["dimension"]: r["final_verdict"] for r in rows},
        evidence=rows,
    )


def incomplete(c, reason, premises, completed=(), *, at_check=False, exhausted=False):
    """Do not relabel already established facts or unattempted dimensions as failed calls."""
    rows = list(completed)
    for d in "CSNM"[len(rows) :]:
        if c["refinement_type"] == "OR" and d in "CM":
            rows.append(evidence(c, d, "NA", "not applicable for alternatives"))
        elif at_check:
            rows.append(evidence(c, d, "Error", reason, executed=not exhausted))
            at_check = False
        else:
            rows.append(evidence(c, d, "Blocked", "prerequisite incomplete: " + reason))
    return _report(rows, premises)


def check(ctx, c, screen, obligations, io):
    rows = []
    try:
        return _check(ctx, c, screen, obligations, io, rows)
    except ModelError as exc:
        exc.partial = incomplete(
            c,
            str(exc),
            screen.get("premises", {}),
            rows,
            at_check=bool(obligations),
            exhausted=isinstance(exc, BudgetError),
        )
        raise


def _check(ctx, c, screen, obligations, io, rows):
    """Check every applicable dimension and retain partial evidence on model failure."""
    require(obligations, "missing obligations")
    children = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
    is_or = c["refinement_type"] == "OR"
    obs = {o["obligation_id"]: o["source_span"] for o in obligations}
    require(
        len(obs) == len(obligations)
        and all(anchored_obligation(o, ctx["parent_text"]) for o in obligations),
        "obligations",
    )
    # Only grounded parent fields, no model history, identifiers of source calls, or declarations.
    fields = ("actor", "action", "object", "scope", "condition", "expected_outcome", "dependency")
    bindings = {
        o["obligation_id"]: {k: o[k] for k in fields if anchored(o.get(k), ctx["parent_text"])}
        for o in obligations
    }
    premises = screen["premises"]
    require(set(premises) == (set(children) if is_or else {"*"}), "premise scope")
    groups = (
        [({i: s}, premises[i]) for i, s in children.items()]
        if is_or
        else [(children, premises["*"])]
    )
    cs = consistency(ctx, c, children, premises.get("*", []), io)
    if not is_or:
        from resource_check import review

        review(ctx, children, premises["*"], cs, io)
    rows.append(cs)
    scopes = [
        analyze(ctx, group, allowed, obs, bindings, io, alternative=is_or)
        for group, allowed in groups
    ]
    failed = [z for z in scopes if z["verdict"] == "Fail"]
    missing = sorted({i for scope in failed for i in scope["missing"]})
    ss = evidence(
        c,
        "S",
        aggregate([z["verdict"] for z in scopes]),
        "joint effects, anchored obligation contrasts and scope counterexamples",
        source_span=[obs[i] for i in missing] if missing else list(obs.values()),
        supporting_subgoal_ids=sorted(
            {i for z in scopes for k in z["supported"] for i in z["matched"][k]}
        ),
        supported_obligation_ids=[k for k in obs if all(k in z["supported"] for z in scopes)],
        missing_obligation_ids=missing,
        defect_ids=[z["duties"][0] for z in failed] if is_or else [],
        related_ids=(
            sorted(
                {sid for z in failed for sid in z["related_ids"]}
                | {sid for z in failed for k in z["missing"] for sid in z["matched"][k]}
            )
            if not is_or
            else []
        ),
        counterexample=" ".join(z["counterexample"] for z in failed),
        scopes=scopes,
    )
    rows.append(ss)
    ns = novelty(ctx, c, children, scopes, io)
    rows.append(ns)
    ms = minimality(ctx, c, children, obs, bindings, scopes[0], io, cs["final_verdict"])
    rows.append(ms)
    return _report(rows, premises)
