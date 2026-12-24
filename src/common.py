"""Model failures and deterministic identifiers."""

import hashlib
import json


class ModelError(RuntimeError):
    pass


class BudgetError(ModelError):
    pass


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()
