"""Reserve the cost of a full recheck and protect already supported duties."""

import recombine
from common import ModelError, digest
from language import unbound
from settings import FULL


def _evidence(row, dim):
    return next(e for e in row["report"]["evidence"] if e["dimension"] == dim)


def recheck_bound(c, ins):
    """Upper bound before sharing any exact model keys within one full recheck."""
    growing = "ADD_CHILD" in ins["permitted_operations"] or ins.get("operation") == "ADD_CHILD"
    n = len(c["subgoal_ids"]) + int(growing)
    k = len(ins["obligations"])
    # One coverage invocation, one counterexample review, three parent scores,
    # and one pair of scores per obligation for each group or leave-one-out test.
    analysis = 5 + 2 * k

    def screen(m):
        return (2**m + 2 * m) if m else 0

    if c["refinement_type"] == "OR":
        return sum(screen(len(facts)) for facts in c["assumption_scope"].values()) + n * (
            analysis + 2
        )
    m = len(c["declared_assumptions"])
    pairs = (n + m) * (n + m - 1) // 2
    return screen(m) + 3 * pairs + analysis * (1 + n) + 2 * n


def _coverage(z, ins):
    return (
        z["joint"] == "supported"
        and not z["rejected_quotes"]
        and not z["gap_ids"]
        and not z["missing"]
        and not z["proposed_counterexample"].strip()
        and set(z["supported"]) == set(ins["obligations"])
        and all(
            z["matched"][oid]
            and set(z["matched"][oid]) <= set(z["duties"])
            and z["signals"][oid]["value"] > z["signals"][oid]["prior"]
            for oid in ins["obligations"]
        )
    )


def protection(ctx, row, revised, ins):
    """Additional safety after normal admission. Do not recode a verdict."""
    c, new = row["candidate"], revised["candidate"]
    if not revised["decision"]["admission_eligibility"]:
        return "base " + revised["category"]
    v0, v1 = row["report"]["verdicts"], revised["report"]["verdicts"]
    dim = ins["failed_dimension"]
    if (
        ins["original_candidate_id"] != c["candidate_id"]
        or v0[dim] != "Fail"
        or new.get("origin_candidate_id") != c["candidate_id"]
        or any(
            new[k] != c[k]
            for k in ("parent_id", "parent_text", "refinement_type", "declared_assumptions")
        )
        or (c["refinement_type"] == "OR" and new["assumption_scope"] != c["assumption_scope"])
    ):
        return "invalid ownership"
    goals = dict(zip(new["subgoal_ids"], new["subgoal_texts"], strict=True))
    if any(goals.get(s) != t for s, t in ins["protected_subgoals"].items()):
        return "unauthorized edit"
    for d in "CSNM":
        ev = _evidence(revised, d)
        na = d in "CM" and new["refinement_type"] == "OR"
        blocked = d == "M" and v1[d] == "Blocked" and "Unknown" in (v1["C"], v1["S"])
        if (
            ev["candidate_id"] != new["candidate_id"]
            or ev["final_verdict"] != v1[d]
            or ev["applicable"] == na
            or (na and v1[d] != "NA")
            or (not na and not blocked and (not ev["executed"] or v1[d] not in ("Pass", "Unknown")))
        ):
            return "incomplete recheck " + d
        if v0[d] == "Pass" and v1[d] != "Pass":
            return "lost pass " + d
    facts = revised["screen"]["premises"]
    groups = (
        [(new["subgoal_texts"], facts["*"])]
        if new["refinement_type"] == "AND"
        else [([t], facts[s]) for s, t in goals.items()]
    )
    if any(unbound(texts, allowed, ctx["domain"]) for texts, allowed in groups):
        return "unbound reference"
    old_scopes = _evidence(row, "S")["scopes"]
    new_scopes = _evidence(revised, "S")["scopes"]
    for a, b in zip(old_scopes, new_scopes, strict=True):
        if not set(a["supported"]) <= set(b["supported"]) or (
            a["verdict"] == "Pass" and b["verdict"] != "Pass"
        ):
            return "lost supported obligation or branch"
        if (a["verdict"] == "Fail") and not _coverage(b, ins):
            return "uncorroborated coverage"
    return None


def apply(ctx, initial, rows, obligations, event, io, inspect):
    event["repair_status"] = "no confirmed repairable defect"
    if any(r["decision"]["admission_eligibility"] and r["category"] == "pass" for r in rows):
        event["repair_status"] = "passed candidate available"
        return
    chosen = recombine.plan(ctx, initial, rows, obligations, event)
    if not chosen:
        return
    row, ins = chosen
    c = row["candidate"]
    assert row["category"] == "rejected" and ins["original_candidate_id"] == c["candidate_id"]
    event["instruction"] = ins
    before = digest(c)
    direct = bool(ins.get("donor", {}).get("direct"))
    start, checks = io.generated, len(io.checked)
    reserve = (
        FULL["generation_reserve"]
        if any(r["decision"]["admission_eligibility"] for r in rows)
        else 0
    )
    bound = recheck_bound(c, ins) + int(c["refinement_type"] == "AND")
    if (not direct and io.gen_limit - start <= reserve) or io.check_limit - checks < bound:
        event["repair_status"] = "budget protected"
        return
    io.phase = "repair"
    try:
        draft = recombine.revise(ctx, c, ins, io)
        event["repair_status"] = "invalid draft"
        if draft is None:
            return
        revised = inspect(ctx, draft, obligations, io, "feedback")
        rows.append(revised)
        decision = revised["decision"]
        reason = protection(ctx, row, revised, ins)
        if reason:
            decision.update(admission_eligibility=False, decision_reason=reason)
        ok = decision["admission_eligibility"]
        event["repair_status"] = "eligible draft" if ok else "failed recheck"
    except ModelError as exc:
        event["repair_status"] = str(exc)
        event["repair_error"] = str(exc)
    finally:
        assert digest(c) == before and 0 <= io.generated - start <= 1
        assert len(io.checked) - checks <= bound
