"""Prepare models, start a local endpoint, or refine a requirement."""

import argparse
import json
import sys
from pathlib import Path

from broker import IO, Bank
from engine import run
from models import PORTS, Backend, prepare, serve
from settings import FULL, MODELS, ROOT, read


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    download = actions.add_parser(
        "prepare", help="Download the checkpoints and the sentence tokenizer"
    )
    server = actions.add_parser("serve", help="Start one model server in the foreground")
    server.add_argument("role", choices=PORTS)
    server.add_argument("--port", type=int)
    refine = actions.add_parser("refine", help="Build and export one goal tree")
    for action in (server, download, refine):
        action.add_argument(
            "--models", type=Path, default=Path("models"), help="Dedicated model cache directory"
        )
    for action in (download, refine):
        action.add_argument("--generator", choices=("gemma", "glm"), default="gemma")
    source = refine.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", help="Instance ID in data/instances.json")
    source.add_argument(
        "--input", type=Path, help="One JSON object with root_goal and domain_description"
    )
    refine.add_argument("--seed", type=int, choices=(101, 202, 303), default=101)
    refine.add_argument("--generator-port", type=int, default=PORTS["gemma"])
    refine.add_argument("--checker-port", type=int, default=PORTS["qwen"])
    refine.add_argument("--output", type=Path, required=True, help="A new directory for the result")
    return cli


def root_context(args):
    if args.case is not None:
        matches = [row for row in read(ROOT / "data/instances.json") if row["id"] == args.case]
        if len(matches) != 1:
            raise ValueError(f"Expected one instance for {args.case!r}")
        row = matches[0]
    else:
        row = read(args.input)
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("root_goal"), str)
        or not row["root_goal"].strip()
    ):
        raise ValueError("root_goal must be a nonempty string")
    domain = row.get("domain_description", "")
    if domain is not None and not isinstance(domain, str):
        raise ValueError("domain_description must be text or null")
    return dict(
        parent_id="g0",
        parent_text=row["root_goal"],
        domain=domain if domain is not None else "",
        ancestors=[],
        and_only=False,
        seed=args.seed,
    )


def decision(event):
    options = []
    for row in event["rows"]:
        c = row["candidate"]
        d = row["decision"]
        choice = dict(
            id=c["candidate_id"],
            type=c["refinement_type"],
            origin=row["origin"],
            subgoals=c["subgoal_texts"],
            checks=d["semantic_verdicts"],
            decision=d["decision_reason"],
            eligible=d["admission_eligibility"],
        )
        if "screen" in row:
            choice["premises"] = row["screen"]["premises"]
            if row["screen"]["excluded"]:
                choice["excluded"] = row["screen"]["excluded"]
        if row.get("error"):
            choice["error"] = row["error"]
        if c.get("origin_candidate_id"):
            choice["revises"] = c["origin_candidate_id"]
        options.append(choice)
    step = dict(
        parent=event["parent_id"],
        obligations=[o["source_span"] for o in event["obligations"]],
        candidates=options,
        repair=event["repair_status"],
        selected=event["winner"],
    )
    if "obligation_error" in event:
        step["error"] = event["obligation_error"]
    if "instruction" in event:
        ins = event["instruction"]
        donor = ins["donor"]
        step["edit"] = dict(
            target=ins["original_candidate_id"],
            operation=ins["operation"],
            missing=ins["obligations"][donor["obligation_id"]],
            counterexample=ins["verified_evidence"]["counterexample"],
            donor=donor["candidate_id"],
            duty=donor["duty_id"],
            scope=ins["allowed_edit_scope"],
        )
    return step


def export(result, root, generator, output):
    errors = result["model_errors"]
    tree = dict(
        root="g0", goal=root["parent_text"], relations=result["projection"], stops=result["stops"]
    )
    trace = dict(
        generator=MODELS[generator]["repo"],
        seed=root["seed"],
        generations=result["generated"],
        distinct_checks=result["checked"],
        requests=result["requests"],
        steps=[decision(e) for e in result["events"]],
        model_errors=errors,
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, value in [("tree", tree), ("decisions", trace)]:
        with (output / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    return errors


def refine(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    root = root_context(args)
    backend = Backend(args.models.resolve(), args.generator, args.generator_port, args.checker_port)
    backend.preflight()
    io = IO(args.generator, Bank(backend), args.seed)
    result = run(root, io)
    assert (
        result["generated"] <= FULL["generation_limit"] and result["checked"] <= FULL["check_limit"]
    )
    assert [e["relation"] for e in result["events"] if e["winner"]] == result["tree"]
    errors = export(result, root, args.generator, args.output)
    print(f"{len(result['tree'])} relations written to {args.output}")
    technical = sum(
        bool(
            e.get("obligation_error")
            or any(r["category"] == "technical" for r in e["rows"])
            or e.get("repair_error")
        )
        for e in result["events"]
    )
    if errors or technical:
        print(
            f"{len(errors)} model errors, {technical} steps with incomplete checks. See decisions.json.",
            file=sys.stderr,
        )
    if backend.transport_failed:
        return 2
    empty = sum(reason == "empty pool" for _, reason in result["stops"])
    if empty:
        print(f"No usable proposals at {empty} node(s). See tree.json.", file=sys.stderr)
    if not result["tree"] and (empty or errors or technical):
        return 3
    return 0


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Run Python without -O so that method invariants are checked")
    args = parser().parse_args(argv)
    if args.action == "prepare":
        prepare(args.models.resolve(), args.generator)
    elif args.action == "serve":
        serve(
            args.models.resolve(),
            args.role,
            args.port if args.port is not None else PORTS[args.role],
        )
    else:
        return refine(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
