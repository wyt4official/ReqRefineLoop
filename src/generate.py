"""Generate joint plans or a sequence of independent alternative strategies."""

import json
import re

from common import BudgetError, ModelError
from settings import FULL, MODELS, PROMPTS, render

GUIDE = PROMPTS["generation"]


def plan_and(user, index):
    """Apply a distinct responsibility split to each additional AND proposal."""
    if index == 0:
        return user
    header = GUIDE["output_header"]
    assert user.count(header) == 1
    approach = GUIDE["outcome"] if index == 1 else GUIDE["dependencies"]
    return user.replace(header, approach + GUIDE["guidance"] + header)


def request(system, user, seed, model):
    return dict(
        model=MODELS[model]["repo"],
        seed=seed,
        **FULL["generation"],
        messages=[
            dict(role="system", content=system),
            dict(role="user", content=user + GUIDE["format_guard"]),
        ],
    )


def _parse(text):
    """Accept a JSON object, including one wrapped in explanatory text."""
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except ValueError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except ValueError:
                pass
        return None


def _declare(answer):
    if not isinstance(answer, dict):
        return None
    raw = answer.get("assumptions")
    if raw is None:
        return []
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
        return None
    return [s.strip() for s in raw if s.strip()]


def _candidate(ctx, index, op, texts, facts, scope):
    return dict(
        candidate_id=f"{ctx['parent_id']}.candidate.{index + 1}",
        parent_id=ctx["parent_id"],
        parent_text=ctx["parent_text"],
        refinement_type=op,
        subgoal_ids=list(scope),
        subgoal_texts=texts,
        declared_assumptions=facts,
        assumption_scope=scope,
    )


def pool(ctx, io):
    system = render("system_kaos.j2")
    args = dict(
        parent_label=ctx["parent_text"], domain_desc=ctx["domain"], ancestors=ctx["ancestors"]
    )

    def questions(kind):
        prompts = (GUIDE[f"{kind}_question"], GUIDE["assumptions"])
        return [prompt.format(goal=ctx["parent_text"]) for prompt in prompts]

    def draw(prompt):
        # Retry only an unparseable response. Each attempt consumes a generation.
        for _ in range(FULL["json_attempts"]):
            try:
                text, _ = io.call("generate", request(system, prompt, ctx["seed"], io.model))
            except BudgetError:
                raise
            except ModelError:
                return None
            answer = _parse(text)
            if answer is not None:
                return answer
        return None

    and_prompt = render(
        "expand_ideation.j2",
        questions=questions("and"),
        output_header=GUIDE["output_header"],
        **args,
    )
    candidates = []
    for i in range(3 if ctx["and_only"] else 2):
        prompt = plan_and(and_prompt, i)
        try:
            obj = draw(prompt)
        except BudgetError:
            return candidates
        facts = _declare(obj)
        if facts is None or str(obj.get("refinement_type")).strip().upper() != "AND":
            continue
        sub = obj.get("subgoals")
        if not isinstance(sub, list) or not all(isinstance(x, str) for x in sub):
            continue
        texts = [s.strip() for s in sub if s.strip()]
        if len(texts) < 2:
            continue
        scope = {f"s{n + 1}": list(facts) for n in range(len(texts))}
        candidates.append(_candidate(ctx, i, "AND", texts, facts, scope))
    if ctx["and_only"]:
        return candidates

    # Only the alternative goals condition the next draw; premises remain local.
    strategies, scopes, canonical = [], {}, {}
    for n in range(3):
        prompt = render(
            "expand_or_propose.j2",
            questions=questions("or"),
            proposed=strategies,
            index=n + 1,
            total=3,
            **args,
        )
        try:
            obj = draw(prompt)
        except BudgetError:
            break
        facts = _declare(obj)
        if facts is None or not isinstance(obj.get("strategy"), str):
            continue
        goal = obj["strategy"].strip()
        if not goal or goal.lower() in {g.lower() for g in strategies}:
            continue
        strategies.append(goal)
        for a in facts:
            canonical.setdefault(a.lower(), a)
        scopes[f"s{len(strategies)}"] = list(dict.fromkeys(canonical[a.lower()] for a in facts))
    if len(strategies) >= 2:
        candidates.append(_candidate(ctx, 2, "OR", strategies, list(canonical.values()), scopes))
    return candidates
