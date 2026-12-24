"""Create an edit instruction from a verified omission and validate the local edit."""

import json
import re
from copy import deepcopy

ADD = "AddMissingObligation"
ALT = "RegenerateAlternative"


def _failed(report, dim):
    if report["verdicts"].get(dim) != "Fail":
        return None
    return next(
        (
            e
            for e in report["evidence"]
            if e["dimension"] == dim
            and e["executed"]
            and e["applicable"]
            and e["final_verdict"] == "Fail"
        ),
        None,
    )


def _redundant(c, report):
    if c["refinement_type"] != "AND" or report["verdicts"]["S"] != "Pass":
        return None
    e = _failed(report, "M")
    return next((s for s in (e or {}).get("redundant_ids", []) if s in c["subgoal_ids"]), None)


def deletion(c, report):
    """Deterministic trial, never recursively invoked and never self-admitted."""
    sid = _redundant(c, report)
    if not sid or len(c["subgoal_ids"]) < 3:
        return None
    result = deepcopy(c)
    i = result["subgoal_ids"].index(sid)
    result["subgoal_ids"].pop(i)
    result["subgoal_texts"].pop(i)
    result["assumption_scope"].pop(sid)
    result.update(
        candidate_id=c["candidate_id"] + ":delete:" + sid,
        origin_candidate_id=c["candidate_id"],
    )
    return result


def instruction(ctx, c, report, obligations):
    """Build one evidence-bound edit policy. Unknown and detector alarms cannot authorize edits."""
    ids = c["subgoal_ids"]
    is_or = c["refinement_type"] == "OR"
    obligation_ids = {o["obligation_id"] for o in obligations}
    if (
        not obligation_ids
        or c["parent_id"] != ctx["parent_id"]
        or c["parent_text"] != ctx["parent_text"]
        or "Error" in report["verdicts"].values()
    ):
        return None
    # The matching step requires sufficiency to be the sole failed dimension.
    dim = "S"
    e = _failed(report, dim)
    if not e or e["candidate_id"] != c["candidate_id"]:
        return None
    bad = [s for s in ids if s in e.get("defect_ids", [])]
    missing = [x for x in e.get("missing_obligation_ids", []) if x in obligation_ids]
    if is_or:
        if not bad:
            return None
        scope = bad
        ops = [ALT]
    else:
        if not missing and not bad:
            return None
        ops = [ADD]
    premises = report["premises"]
    if is_or:
        facts = {
            sid: [x for x in premises[sid] if x in c["assumption_scope"][sid]] for sid in scope
        }
    else:
        facts = {"*": [x for x in premises["*"] if x in c["declared_assumptions"]]}
    return dict(
        original_candidate_id=c["candidate_id"],
        failed_dimension=dim,
        verified_evidence={"counterexample": e["counterexample"]},
        permitted_operations=ops,
        obligations={o["obligation_id"]: o["source_span"] for o in obligations},
        permitted_premises=facts,
    )


def _norm(s):
    return " ".join(s.casefold().split())


def parse(c, ins, raw):
    """Never silently repair parser errors, edit a protected row, or change OR ownership."""
    if isinstance(raw, str):
        fence = re.fullmatch(r"\s*`{3}(?:json)?\s*(\{.*\})\s*`{3}\s*", raw, re.I | re.S)
        if fence:
            raw = fence.group(1)
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"operation", "replacements"}:
        return None
    op, texts = obj["operation"], obj["replacements"]
    if op not in ins["permitted_operations"] or not isinstance(texts, list) or not texts:
        return None
    if not all(isinstance(t, str) and t.strip() for t in texts):
        return None
    texts = [t.strip() for t in texts]
    scope = ins["allowed_edit_scope"]
    if len(texts) - len(scope) not in ([0, 1] if op == ADD else [0]):
        return None
    goals = dict(zip(c["subgoal_ids"], c["subgoal_texts"], strict=True))
    if op == ALT and any(_norm(goals[s]) == _norm(t) for s, t in zip(scope, texts)):
        return None
    new = deepcopy(c)
    for i, sid in enumerate(scope):
        goals[sid] = texts[i]
    if len(texts) > len(scope):
        assert c["refinement_type"] == "AND" and op == ADD
        sid = "s" + str(len(goals) + 1)
        while sid in goals:
            sid += "a"
        goals[sid] = texts[-1]
        new["assumption_scope"][sid] = list(c["declared_assumptions"])
    if (
        len(goals) < 2
        or len({_norm(v) for v in goals.values()}) != len(goals)
        or list(goals.values()) == c["subgoal_texts"]
    ):
        return None
    new.update(
        candidate_id=c["candidate_id"] + ":edit",
        origin_candidate_id=c["candidate_id"],
        subgoal_ids=list(goals),
        subgoal_texts=list(goals.values()),
    )
    return new
