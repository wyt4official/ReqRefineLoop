"""Prepare pinned checkpoints, start one vLLM endpoint, and run the local encoders."""

import hashlib
import http.client
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from common import ModelError
from settings import FULL, MODELS

PORTS = {"gemma": 8000, "glm": 8000, "qwen": 8001}


def snapshot(home, role):
    meta = MODELS[role]
    return home / ("models--" + meta["repo"].replace("/", "--")) / "snapshots" / meta["revision"]


def verify(home, role):
    path = snapshot(home, role)
    for name, expected in MODELS[role]["sha256"].items():
        f = path / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Missing or mismatched model resource: {f}")
    if role == "mc" and (path.parents[1] / "refs/main").read_text().strip() != path.name:
        raise RuntimeError("MiniCheck cache is not pinned to the configured revision")
    return path


def prepare(home, generator):
    import nltk
    from huggingface_hub import snapshot_download

    nltk.download("punkt_tab", raise_on_error=True)
    for role in (generator, "qwen", "mc", "nli"):
        m = MODELS[role]
        path = Path(snapshot_download(m["repo"], revision=m["revision"], cache_dir=home))
        if role == "mc":
            # The MiniCheck library resolves its model by name at the main ref.
            ref = path.parents[1] / "refs/main"
            ref.parent.mkdir(parents=True, exist_ok=True)
            if not ref.exists():
                with ref.open("x", encoding="ascii") as f:
                    f.write(m["revision"])
        verify(home, role)


def server_args(home, role, port):
    m = MODELS[role]
    path = verify(home, role)
    args = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(path),
        "--served-model-name",
        m["repo"],
        "--dtype",
        m["dtype"],
        "--tensor-parallel-size",
        str(m["tp"]),
        "--max-model-len",
        str(m["max_model_len"]),
        "--max-num-seqs",
        str(m["max_num_seqs"]),
        "--gpu-memory-utilization",
        "0.9",
        "--enforce-eager",
        "--max-num-batched-tokens",
        "4096",
        "--chat-template",
        str(path / "chat_template.jinja"),
    ]
    if role != "qwen":
        args.extend(
            [
                "--generation-config",
                m["generation_config"],
                "--reasoning-parser",
                m["reasoning_parser"],
            ]
        )
        if m["language_model_only"]:
            args.append("--language-model-only")
        if "eos_token_id" in m:
            args.extend(
                ["--override-generation-config", json.dumps({"eos_token_id": m["eos_token_id"]})]
            )
    return args


def serve(home, role, port):
    args = server_args(home, role, port)
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="4")
    os.execv(args[0], args)


def local(port, body=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    try:
        if body is None:
            client.request("GET", "/v1/models", headers=headers)
        else:
            client.request("POST", "/v1/chat/completions", json.dumps(body).encode(), headers)
        response = client.getresponse()
        raw = response.read().decode()
        if response.status != 200:
            raise ConnectionError(f"HTTP {response.status} on port {port}: {raw[:400]}")
        return json.loads(raw)
    finally:
        client.close()


def chat_body(kind, payload, generator):
    body = dict(payload)
    if kind == "qwen":
        body.update(model=MODELS["qwen"]["repo"], **FULL["verification"])
    else:
        body.update(body.pop("extra_body"))
        if body["model"] != MODELS[generator]["repo"]:
            raise ValueError("Generator and prompt configuration disagree")
    return body


class Backend:
    def __init__(self, home, generator, generator_port, checker_port):
        self.home = home
        self.transport_failed = False
        self.generator = generator
        self.ports = {generator: generator_port, "qwen": checker_port}

    def preflight(self):
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
        )
        for role, port in self.ports.items():
            model = local(port)["data"][0]
            if (
                model["id"] != MODELS[role]["repo"]
                or model["max_model_len"] != MODELS[role]["max_model_len"]
            ):
                raise RuntimeError(f"Unexpected {role} model or context length on port {port}")
        import nltk
        import torch

        nltk.data.find("tokenizers/punkt_tab/english/")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the two encoders")
        for role in ("mc", "nli"):
            self.encoder(role)

    @lru_cache(maxsize=2)
    def encoder(self, role):
        import torch

        path = verify(self.home, role)
        if role == "nli":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model = (
                AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
                .eval()
                .cuda()
            )
            result = (tok, model)
        else:
            from minicheck.minicheck import MiniCheck

            result = MiniCheck(model_name="flan-t5-large", cache_dir=str(self.home))
            model = result.model.model
        p = next(model.parameters())
        if p.device != torch.device("cuda:0") or p.dtype != getattr(torch, MODELS[role]["dtype"]):
            raise RuntimeError(f"Unexpected {role} device or precision: {p.device}, {p.dtype}")
        return result

    def __call__(self, kind, payload):
        if kind == "nli":
            tok, model = self.encoder(kind)
            if len(tok(*payload, truncation=False)["input_ids"]) > 512:
                raise ModelError("NLI input would be truncated")
            return nli_probs(tok, model, *payload)
        if kind == "mc":
            return minicheck_support(self.encoder(kind), *payload)
        role = "qwen" if kind == "qwen" else self.generator
        body = chat_body(kind, payload, self.generator)
        try:
            wire = local(self.ports[role], body)
            if wire["model"] != MODELS[role]["repo"]:
                raise RuntimeError(f"Unexpected model returned by {role}")
            choice = wire["choices"][0]
            if choice["finish_reason"] != "stop" or not choice["message"]["content"]:
                raise ModelError("Incomplete " + role + " output: " + str(choice["finish_reason"]))
            if wire["usage"]["prompt_tokens"] > MODELS[role]["max_model_len"] - body["max_tokens"]:
                raise RuntimeError("Context limit exceeded")
            return choice["message"]["content"]
        except (OSError, http.client.HTTPException, ValueError) as error:
            self.transport_failed = True
            raise ModelError(str(error)) from error


def minicheck_support(mc, doc: str, claim: str) -> float:
    """P(claim is supported by doc) in [0,1] — MiniCheck grounded entailment.
    An empty document supports nothing (and MiniCheck raises on an empty chunk list), so
    short-circuit to 0.0."""
    if not (doc and doc.strip()) or not (claim and claim.strip()):
        return 0.0
    out = mc.score(docs=[doc], claims=[claim])
    # MiniCheck.score returns (pred_labels, raw_probs, ...) across versions
    raw = out[1] if isinstance(out, (tuple, list)) and len(out) >= 2 else out
    try:
        if len(raw) != 1 or isinstance(raw, (str, bytes, dict)):
            raise ValueError("Expected one raw probability")
        score = float(raw[0])
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise ValueError("MiniCheck did not return a score for the requested pair") from exc
    if not 0.0 <= score <= 1.0:
        raise ValueError("MiniCheck returned an invalid probability")
    return score


def nli_probs(tok, mdl, premise: str, hypothesis: str) -> dict:
    """DeBERTa-v3 NLI label probs. Label order for this checkpoint:
    0=entailment, 1=neutral, 2=contradiction."""
    import torch

    enc = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    if next(mdl.parameters()).is_cuda:
        enc = {k: v.cuda() for k, v in enc.items()}
    with torch.no_grad():
        probs = torch.softmax(mdl(**enc).logits[0], dim=-1).tolist()
    labels = {int(i): str(label).lower() for i, label in mdl.config.id2label.items()}
    if (
        set(labels) != {0, 1, 2}
        or set(labels.values()) != {"entailment", "neutral", "contradiction"}
        or len(probs) != 3
        or any(not 0.0 <= p <= 1.0 for p in probs)
    ):
        raise ValueError("Invalid NLI label mapping or probabilities")
    return {labels[i]: value for i, value in enumerate(probs)}
