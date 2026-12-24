"""Shared parameters of the full refinement method."""

import json
import tomllib
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


PROMPTS = tomllib.loads((CONFIGS / "prompts/messages.toml").read_text(encoding="utf-8"))
FULL = read(CONFIGS / "full.json")
MODELS = read(CONFIGS / "models.json")
LIMITS = FULL["verification_tokens"]
THRESHOLDS = FULL["thresholds"]
CONFLICT_THRESHOLD = THRESHOLDS["conflict"]
BRIDGE_THRESHOLD = THRESHOLDS["bridge"]
EQUIVALENCE_THRESHOLD = THRESHOLDS["equivalence"]


def theta_pass(domain):
    return THRESHOLDS["background"]["domain" if domain else "bare"]


_templates = Environment(
    loader=FileSystemLoader(str(CONFIGS / "prompts")),
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,
)


def render(template, **values):
    return _templates.get_template(template).render(**values)
