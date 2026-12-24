"""Build a goal tree breadth first, inspecting each proposal in its local scope."""

from collections import deque
from copy import deepcopy

import checker
import generate
import policy
import repair
import scope
from common import ModelError, digest
from settings import FULL


def structural(ctx, c):
    texts = c["subgoal_texts"]
    if not (
        c["parent_id"] == ctx["parent_id"]
        and c["parent_text"] == ctx["parent_text"]
        and (not ctx["and_only"] or c["refinement_type"] == "AND")
        and len(texts) >= 2
        and all(isinstance(x, str) and x.strip() for x in texts)
        and len({" ".join(x.casefold().split()) for x in texts}) == len(texts)
    ):
        return False
    try:
        scope.groups(c)
    except (ValueError, KeyError, TypeError):
        return False
    return True


def category(c, report):
    v = report["verdicts"]
    if "Error" in v.values():
        return "technical"
    if "Fail" in v.values():
        return "rejected"
    active = "SN" if c["refinement_type"] == "OR" else "CSNM"
    for k in "CSNM":
        if k not in active:
            if v.get(k) != "NA":
                return "technical"
        elif v.get(k) not in ("Pass", "Unknown"):
            if not (k == "M" and v.get(k) == "Blocked" and "Unknown" in (v["C"], v["S"])):
                return "technical"
    return "pass" if all(v[k] == "Pass" for k in active) else "fallback"


def select(rows):
    options = [r for r in rows if r["decision"]["admission_eligibility"]]
    if not options:
        return None
    # Lexicographic tiers. Keep all contenders until the final tie break.
    for key in ("pass", "S", "N"):
        better = [
            r
            for r in options
            if (
                r["category"] == "pass" if key == "pass" else r["report"]["verdicts"][key] == "Pass"
            )
        ]
        options = better or options
    if len({r["candidate"]["refinement_type"] for r in options}) == 1:
        for key in ("C", "M"):
            better = [r for r in options if r["report"]["verdicts"][key] == "Pass"]
            options = better or options
    return options[0]


def inspect(ctx, c, obligations, io, origin):
    row = dict(candidate=c, origin=origin, report=None)
    if not structural(ctx, c):
        cat = "structural_rejection"
    else:
        try:
            if not obligations:
                raise ModelError("No verified parent obligations")
            io.phase = "check"
            screen = scope.screen(ctx, c, io)
            row["screen"] = screen
            # Only screened premises enter the independent checks.
            filtered = {
                k: c[k]
                for k in (
                    "candidate_id",
                    "parent_text",
                    "parent_id",
                    "subgoal_ids",
                    "subgoal_texts",
                    "refinement_type",
                )
            }
            check_ctx = {k: ctx[k] for k in ("parent_text", "domain")}
            report = checker.check(
                check_ctx, filtered, {"premises": screen["premises"]}, obligations, io
            )
            assert [e["dimension"] for e in report["evidence"]] == list("CSNM")
            assert all(
                e["candidate_id"] == c["candidate_id"]
                and e["final_verdict"] == report["verdicts"][e["dimension"]]
                for e in report["evidence"]
            )
            cat = category(c, report)
            row["report"] = report
        except ModelError as exc:
            cat = "technical"
            row["error"] = str(exc)
            row["report"] = getattr(exc, "partial", None) or checker.incomplete(c, str(exc), {})
    row["category"] = cat
    row["decision"] = dict(
        semantic_verdicts=row["report"]["verdicts"] if row["report"] else {},
        admission_eligibility=cat in ("pass", "fallback"),
        decision_reason=cat,
    )
    return row


def prevent(row, reason):
    row["decision"].update(admission_eligibility=False, decision_reason=reason)


def step(ctx, io):
    event = dict(
        parent_id=ctx["parent_id"],
        rows=[],
        obligations=[],
        context=ctx,
    )
    try:
        # Extract obligations before generating any candidates.
        event["obligations"] = checker.extract({k: ctx[k] for k in ("parent_text", "domain")}, io)
    except ModelError as exc:
        event["obligation_error"] = str(exc)
    obligations = event["obligations"]
    frozen = digest(obligations)
    io.phase = "generate"
    pool = generate.pool(ctx, io)
    assert len(pool) <= 3
    rows = event["rows"]

    rows.extend(inspect(ctx, c, obligations, io, "initial") for c in pool)
    event["pool_binding"] = digest([io.context, ctx, obligations, pool])
    for item in rows:
        item["pool_binding"] = event["pool_binding"]
    initial = rows.copy()
    for row in initial:
        if row["category"] != "rejected":
            continue
        projected = repair.deletion(row["candidate"], row["report"])
        if projected:
            trial = inspect(ctx, projected, obligations, io, "deterministic")
            if trial["category"] != "pass":
                prevent(trial, "deletion failed full recheck")
            rows.append(trial)
    policy.apply(ctx, initial, rows, obligations, event, io, inspect)
    assert digest(obligations) == frozen
    return finalize(ctx, event)


def finalize(ctx, event):
    rows = event["rows"]
    winner = select(rows)
    ids = [r["candidate"]["candidate_id"] for r in rows]
    assert len(ids) == len(set(ids))
    event["winner"] = winner["candidate"]["candidate_id"] if winner else None
    if winner:
        c = deepcopy(winner["candidate"])
        assert structural(ctx, c)
        c["child_node_ids"] = [f"{ctx['parent_id']}.{i}" for i, _ in enumerate(c["subgoal_ids"])]
        event["relation"] = c
    return event


def run(root, io):
    tree, events, stops = [], [], []
    frontier = deque([root])
    while frontier:
        ctx = dict(frontier.popleft())
        nid = ctx["parent_id"]
        if (
            len(ctx["ancestors"]) >= FULL["depth"]
            or io.generated >= io.gen_limit
            or (len(io.checked) >= io.check_limit)
        ):
            reason = "depth" if len(ctx["ancestors"]) >= FULL["depth"] else "budget"
            stops.append([nid, reason])
            continue
        io.begin(ctx, tree)
        event = step(ctx, io)
        events.append(event)
        if not event["winner"]:
            stops.append(
                [
                    nid,
                    (
                        "technical"
                        if any(r["category"] == "technical" for r in event["rows"])
                        else "no eligible candidate" if event["rows"] else "empty pool"
                    ),
                ]
            )
            continue
        c = event["relation"]
        tree.append(c)
        for k, t in zip(c["child_node_ids"], c["subgoal_texts"], strict=True):
            frontier.append(
                dict(
                    ctx,
                    parent_id=k,
                    parent_text=t,
                    ancestors=ctx["ancestors"] + [ctx["parent_text"]],
                    and_only=c["refinement_type"] == "OR",
                )
            )
    return dict(
        tree=tree,
        events=events,
        stops=stops,
        projection=scope.project(tree),
        generated=io.generated,
        checked=len(io.checked),
        requests=dict(io.requests),
        model_errors=io.errors,
    )
