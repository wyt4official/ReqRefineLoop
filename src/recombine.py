"""Match an omitted obligation to a duty from a peer candidate."""

import json
import re

import repair
from common import digest
from language import terms, unbound
from scope import groups
from settings import FULL, MODELS, PROMPTS


def _same_pool(ctx, initial, rows, obligations, event):
    binding = event.get("pool_binding")
    return (
        binding
        and event["context"] == ctx
        and event["obligations"] == obligations
        and 1 <= len(initial) <= 3
        and len({r["candidate"]["candidate_id"] for r in initial}) == len(initial)
        and all(
            r["origin"] == "initial"
            and r.get("pool_binding") == binding
            and any(r is a for a in rows)
            and any(r is a for a in event["rows"])
            and all(r["candidate"][k] == ctx[k] for k in ("parent_text", "parent_id"))
            for r in initial
        )
    )


def _verified(row):
    if row["category"] not in ("pass", "fallback", "rejected"):
        return False
    c, report = row["candidate"], row["report"]
    if report["premises"] != row["screen"]["premises"]:
        return False
    try:
        owned = groups(c)
    except (KeyError, ValueError, TypeError):
        return False
    return (
        set(report["premises"]) == {k for k, _, _ in owned}
        and all(
            ev["candidate_id"] == c["candidate_id"]
            and ev["final_verdict"] == report["verdicts"][ev["dimension"]]
            for ev in report["evidence"]
        )
        and all(set(report["premises"][k]) <= set(facts) for k, _, facts in owned)
    )


def _gap(ctx, row, obligations):
    """One explicitly missing obligation and one verified scope, never an unknown."""
    if not _verified(row) or row["category"] != "rejected":
        return
    c, report = row["candidate"], row["report"]
    if [d for d, v in report["verdicts"].items() if v == "Fail"] != ["S"]:
        return
    s = report["evidence"][1]
    failed = [z for z in s["scopes"] if z["verdict"] == "Fail"]
    if not s["executed"] or s["evidence_status"] != "confirmed_defect" or len(failed) != 1:
        return
    (z,) = failed
    if len(z["missing"]) != 1 or z["rejected_quotes"] or not z["counterexample"]:
        return
    (oid,) = z["missing"]
    owner = z["duties"][0] if c["refinement_type"] == "OR" else "*"
    check = z.get("counterexample_review") or {}
    ob = next((o for o in obligations if o["obligation_id"] == oid), None)
    if (
        ob
        and ob["source_span"]
        and ob["source_span"] in ctx["parent_text"]
        and z["duties"] == ([owner] if owner != "*" else c["subgoal_ids"])
        and z["premises"] == report["premises"][owner]
        and oid in check.get("verified_ids", [])
        and s["missing_obligation_ids"] == [oid]
    ):
        return ob, z, owner


def _anchors(s):
    return terms(s) - {
        "system",
        "user",
        "other",
        "their",
        "this",
        "service",
        "s",
        "via",
        "us",
        "within",
        "through",
        "all",
        "more",
        "than",
        "them",
        "no",
        "have",
        "one",
        "least",
    }


def _numbers(s):
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", s))


def _foreign_qualifiers(text, legal):
    # An unrelated time window, exclusivity or negation is never transferable.
    pattern = r"\b(?:not|never|unless|except|before|after|only|daily|weekly|monthly|yearly|hourly|daytime|nighttime)\b"
    return set(re.findall(pattern, text.casefold())) - set(re.findall(pattern, legal.casefold()))


def _donors(ctx, row, ob, gap, owner, initial):
    """An AND duty may inform ONE alternative. Never pool mutually exclusive branches."""
    c = row["candidate"]
    oid = ob["obligation_id"]
    original = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
    recipients = list(original.values()) if owner == "*" else [original[owner]]
    current = " ".join(recipients)
    parent = ctx["parent_text"]
    role = _anchors(ob.get("object", "")) | _anchors(ob.get("expected_outcome", ""))
    binding = _anchors(ob["source_span"])
    facts = row["report"]["premises"][owner]
    for other in initial:
        d = other["candidate"]
        if other is row or d["refinement_type"] != "AND" or not _verified(other):
            continue
        ec, es, en, _ = other["report"]["evidence"]
        if not all(e["executed"] for e in (ec, es, en)) or len(es["scopes"]) != 1:
            continue
        (z,) = es["scopes"]
        if (
            z["duties"] != d["subgoal_ids"]
            or z["rejected_quotes"]
            or oid not in z["supported"]
            or z["premises"] != other["report"]["premises"]["*"]
            or z["coverage"][oid]["status"] != "supported"
            or z["signals"][oid]["value"] <= z["signals"][oid]["prior"]
        ):
            continue
        for sid, text in zip(d["subgoal_ids"], d["subgoal_texts"], strict=True):
            detail = en["details"][sid]
            if (
                sid not in z["matched"][oid]
                or detail["status"] == "Fail"
                or detail["witness"]
                or not detail["anchored"]
                or any(sid in p["ids"] and p["status"] != "Pass" for p in ec["conflict_pairs"])
            ):
                continue
            quote = next(
                (
                    s["quote"]
                    for s in z["coverage"][oid]["support"]
                    if s["id"] == sid and s["quote"].strip() and s["quote"] in text
                ),
                "",
            )
            shared = _anchors(text) & binding
            novel = _anchors(quote) - terms(current)
            if (
                not shared
                or not novel
                or (role and not role & terms(text))
                or _numbers(text) - _numbers(parent + " " + current)
                or repair._norm(text) in map(repair._norm, c["subgoal_texts"])
                or _foreign_qualifiers(text, parent + " " + current)
            ):
                continue
            # Prefer direct transfer only for an independent absent duty. Other cases
            # must integrate against recipient premises alone, not copy donor facts.
            direct = (
                owner == "*"
                and gap["gap_kind"] == "absent"
                and not gap["related_ids"]
                and z["matched"][oid] == [sid]
                and detail["status"] == "Pass"
                and not d["declared_assumptions"]
                and not unbound([text], facts, ctx["domain"])
                and all(
                    terms(ob.get(k, "")) <= terms(text)
                    for k in ("condition", "scope", "dependency")
                )
            )
            yield dict(
                candidate_id=d["candidate_id"],
                duty_id=sid,
                text=text,
                quote=quote,
                obligation_id=oid,
                recipient_owner=owner,
                recipient_premises_hash=digest(facts),
                novelty=detail["status"],
                binding=sorted(shared),
                contribution=sorted(novel),
                direct=direct,
            )


def _combine(ctx, initial, rows, obligations, event):
    if any(
        r["decision"]["admission_eligibility"] and r["report"]["verdicts"]["S"] == "Pass"
        for r in rows
    ):
        event["repair_status"] = "sufficient alternative"
        return
    candidates = []
    for row in initial:
        gap = _gap(ctx, row, obligations)
        if not gap:
            continue
        ob, z, owner = gap
        c = row["candidate"]
        for source in _donors(ctx, row, ob, z, owner, initial):
            ins = repair.instruction(ctx, c, row["report"], obligations)
            if not ins:
                continue
            goals = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
            if owner != "*":
                scope = [owner]
            elif source["direct"] or not z["related_ids"]:
                scope = []
            else:
                scope = [
                    max(
                        z["related_ids"], key=lambda i: len(terms(goals[i]) & terms(source["text"]))
                    )
                ]
            ins.update(
                allowed_edit_scope=scope,
                protected_subgoals={i: t for i, t in goals.items() if i not in scope},
                donor=source,
                binding={
                    k: ob.get(k, "")
                    for k in (
                        "actor",
                        "action",
                        "object",
                        "scope",
                        "condition",
                        "expected_outcome",
                        "dependency",
                    )
                },
                operation="ADD_CHILD" if not scope else "MERGE_DUTY_INTO_CHILD",
            )
            # Use candidate order to break ties between equally informative sources.
            priority = (
                source["direct"],
                source["novelty"] == "Pass",
                len(set(source["contribution"]) & terms(ob["source_span"])),
                len(source["binding"]),
            )
            candidates.append((priority, row, ins))
    if candidates:
        _, row, ins = max(candidates, key=lambda x: x[0])
        return row, ins
    event["repair_status"] = "no compatible duty"


def plan(ctx, initial, rows, obligations, event):
    if not _same_pool(ctx, initial, rows, obligations, event):
        event["repair_status"] = "no bound initial pool"
        return
    return _combine(ctx, initial, rows, obligations, event)


def request(ctx, c, ins, model):
    ref = ins["donor"]
    original = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
    # For OR the other alternatives (including their facts) stay out of the request.
    owner = ref["recipient_owner"]
    duties = original if owner == "*" else {owner: original[owner]}
    data = dict(
        parent=c["parent_text"],
        domain=ctx["domain"],
        relation=c["refinement_type"],
        facts=ins["permitted_premises"][owner],
        duties=duties,
        edit_only=ins["allowed_edit_scope"],
        operation=ins["operation"],
        missing=ins["obligations"][ref["obligation_id"]],
        binding=ins["binding"],
        contribution=ref["text"],
        supported_quote=ref["quote"],
        witness=ins["verified_evidence"]["counterexample"],
        new_terms=ref["contribution"],
    )
    prompts = PROMPTS["repair"]
    return dict(
        model=MODELS[model]["repo"],
        seed=ctx["seed"],
        **FULL["generation"],
        messages=[
            dict(role="system", content=prompts["system"]),
            dict(role="user", content=prompts["user"] + json.dumps(data, ensure_ascii=False)),
        ],
    )


def _strict(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _integrate(ctx, c, ins, io):
    ref = ins["donor"]
    scope = ins["allowed_edit_scope"]
    owner = ref["recipient_owner"]
    if digest(ins["permitted_premises"][owner]) != ref["recipient_premises_hash"]:
        return
    if ref["direct"]:
        if scope or owner != "*":
            return
        text, quote = ref["text"], ref["quote"]
    else:
        raw, _ = io.call("repair", request(ctx, c, ins, io.model))
        if isinstance(raw, str):
            fence = re.fullmatch(r"\s*`{3}(?:json)?\s*(\{.*\})\s*`{3}\s*", raw, re.I | re.S)
            if fence:
                raw = fence.group(1)
        try:
            obj = json.loads(raw, object_pairs_hook=_strict)
        except (ValueError, TypeError):
            return
        if not isinstance(obj, dict) or set(obj) != {"source_quote", "child"}:
            return
        text, quote = obj["child"], obj["source_quote"]
        if not all(isinstance(s, str) and s.strip() for s in (text, quote)):
            return
        from quotation import supported_span

        quote = supported_span(quote, text, ref["quote"])
        if (
            quote is None
            or not terms(quote) & set(ref["contribution"])
            or not _anchors(text) & set(ref["binding"])
            or repair._norm(text) == repair._norm(c["parent_text"])
        ):
            return
        old = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
        if scope and not _anchors(old[scope[0]]) & terms(text):
            return
        available = " ".join(
            [
                ctx["parent_text"],
                *ins["permitted_premises"][owner],
                *(old.values() if owner == "*" else [old[owner]]),
            ]
        )
        if _numbers(text) - _numbers(available) or _foreign_qualifiers(text, available):
            return
    op = repair.ADD if owner == "*" else repair.ALT
    draft = repair.parse(c, ins, json.dumps(dict(operation=op, replacements=[text])))
    if draft and repair._norm(text) != repair._norm(c["parent_text"]):
        return draft


def revise(ctx, c, ins, io):
    if c["candidate_id"] != ins["original_candidate_id"] or any(
        c[k] != ctx[k] for k in ("parent_id", "parent_text")
    ):
        return
    return _integrate(ctx, c, ins, io)
