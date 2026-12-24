"""Assign assumptions to joint or alternative subgoals."""

from copy import deepcopy

from assumptions import isolate_assumptions
from common import ModelError
from roles import filter_roles
from settings import BRIDGE_THRESHOLD, theta_pass


def groups(c):
    ids, texts = c["subgoal_ids"], c["subgoal_texts"]
    scope, a = c["assumption_scope"], c["declared_assumptions"]
    if (
        len(ids) != len(texts)
        or len(set(ids)) != len(ids)
        or set(scope) != set(ids)
        or any(not isinstance(x, str) or not x.strip() for x in a)
        or any(not isinstance(xs, list) for xs in scope.values())
        or set(a) != {x for xs in scope.values() for x in xs}
    ):
        raise ValueError("Missing or invalid declaration ownership")
    if c["refinement_type"] == "AND":
        if any(set(xs) != set(a) for xs in scope.values()):
            raise ValueError("Invalid joint scope")
        return [("*", texts, a)]
    if c["refinement_type"] != "OR":
        raise ValueError("Unknown operator")
    return [(i, [s], scope[i]) for i, s in zip(ids, texts)]


def screen(ctx, c, io):
    parent, domain = ctx["parent_text"], ctx["domain"]
    premises, excluded = {}, {}

    def mc(doc, claim):
        value, _ = io.call("mc", [doc, claim])
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ModelError("Invalid MiniCheck probability in assumption screen")
        return value

    for owner, goals, declared in groups(c):
        base = isolate_assumptions(
            parent, goals, declared, theta_pass(domain), BRIDGE_THRESHOLD, domain, mc
        )
        kept, dropped = filter_roles(parent, goals, declared, domain, c["refinement_type"], *base)
        premises[owner] = kept
        if dropped:
            excluded[owner] = dropped
    return dict(premises=premises, excluded=excluded)


def project(tree):
    """Keep branch-specific assumptions attached to their owners."""
    relations = []
    for c in tree:
        owned = groups(c)
        ids = dict(zip(c["subgoal_ids"], c["child_node_ids"], strict=True))
        relations.append(
            dict(
                parent_id=c["parent_id"],
                parent=c["parent_text"],
                type=c["refinement_type"],
                groups=[
                    dict(
                        child_ids=list(ids.values()) if k == "*" else [ids[k]],
                        children=kids,
                        assumptions=decl,
                    )
                    for k, kids, decl in owned
                ],
            )
        )
    return deepcopy(relations)
