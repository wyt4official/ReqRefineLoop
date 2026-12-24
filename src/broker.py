"""Account for generation attempts and unique check inputs within a single tree."""

from collections import Counter

from common import BudgetError, ModelError, digest
from settings import FULL, MODELS

GEN = {"generate", "repair"}


def key(kind, payload, context, model):
    namespace = MODELS[model if kind in GEN else kind]["request_namespace"]
    return digest([namespace, kind, payload, context if kind in GEN else None])


class Bank:
    """Reuse identical model requests within a single tree."""

    def __init__(self, backend):
        self.backend = backend
        self.seen = {}

    def get(self, kind, payload, rid):
        if rid in self.seen:
            return self.seen[rid]
        try:
            record = {"value": self.backend(kind, payload)}
        except ModelError as exc:
            record = {"error": str(exc)}
        self.seen[rid] = record
        return record


class IO:
    def __init__(self, model, bank, seed):
        self.model, self.bank, self.seed = model, bank, seed
        self.gen_limit, self.check_limit = FULL["generation_limit"], FULL["check_limit"]
        self.generated, self.checked = 0, set()
        self.requests = Counter()
        self.errors = []
        self.repairs = set()
        self.node = None

    def begin(self, ctx, tree):
        self.node = ctx["parent_id"]
        self.context = gen_context(ctx, tree, 0)
        self.draws = Counter()
        self.phase = "expand"

    def call(self, kind, payload):
        if kind not in ("mc", "nli", "qwen", "generate", "repair"):
            raise AssertionError("Unsupported model role")
        if kind == "repair":
            assert self.phase == "repair" and self.node not in self.repairs
            self.repairs.add(self.node)
        if kind == "generate":
            assert self.phase == "generate"
        context = None
        if kind in GEN:
            assert payload["seed"] == self.seed and self.seed in (101, 202, 303)
            context = stream_context(self.context, kind, self.draws[kind])
            self.draws[kind] += 1
        rid = key(kind, payload, context, self.model)
        if kind in GEN:
            if self.generated >= self.gen_limit:
                raise BudgetError("generation cap")
            self.generated += 1
        else:
            if rid not in self.checked and len(self.checked) >= self.check_limit:
                raise BudgetError("check cap")
            self.checked.add(rid)
        record = self.bank.get(kind, payload, rid)
        self.requests[kind] += 1
        if record.get("error"):
            self.errors.append(dict(node=self.node, role=kind, error=record["error"]))
            raise ModelError(record["error"])
        return record["value"], rid


def gen_context(ctx, tree, spent):
    """Identify the current branch and its position in the tree."""
    return digest(
        [
            ctx["parent_id"],
            ctx["parent_text"],
            ctx["domain"],
            ctx["ancestors"],
            ctx["and_only"],
            ctx["seed"],
            spent,
            [
                {
                    k: c[k]
                    for k in (
                        "parent_id",
                        "child_node_ids",
                        "subgoal_texts",
                        "refinement_type",
                        "declared_assumptions",
                        "assumption_scope",
                    )
                }
                for c in tree
            ],
        ]
    )


def stream_context(snapshot, kind, offset):
    # This fixed namespace is part of the model request identifier.
    return digest(["reqrefineloop.generation", snapshot, kind, offset])
