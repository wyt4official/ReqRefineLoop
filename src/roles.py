"""Classify assumptions by their role in the refinement."""

import re
from collections import Counter

_TOKEN = re.compile("[a-z0-9]+")
_STOP = set(
    "a an and are as at be been being by each for from have has in into is it its must of on or shall should that the their then there this to using via when which with will".split()
)
_GUARANTEE = re.compile(
    r"\b(?:suffic\w*|enough to|always|automatically|guarantee\w*|ensure\w*|entails?|thus|therefore|implies|results? in|lead(?:s)? to|shall|will|must|should|if|whenever|once|provided that)\b",
    re.I,
)
_NARROW = re.compile(
    r"\b(?:only (?:if|when|for|those|the)|except (?:for|when|that)|restricted to|limited to|applies only to)\b",
    re.I,
)
_SYSTEM = re.compile(
    r"\b(?:system|software|application|platform|service)\s+(?:already|automatically|always|itself|is guaranteed to)\b",
    re.I,
)
_LINK = re.compile(
    r"\b(?:(?:is|are) (?:defined|determined|governed|regulated|constrained|measured|represented) by|(?:depends?|based) on|refers? to|corresponds? to|(?:is|are) (?:a |an )?(?:member|part|subset|instance) of)\b",
    re.I,
)
_ENV = re.compile(
    r"\b(?:exists?|available|availability|capabilit(?:y|ies)|can|supports?|permits?|allows?|(?:has|have|includes?|provides?|offers?|exposes?) (?:an? |the )?(?:physical |standard |standardized |existing |external |shared )?(?:access|ability|capacity|capability|method|means|mechanism|interface|channel|service|infrastructure|protocol|resource|facility|functionality)|operates? (?:via|through|under)|is held by)\b",
    re.I,
)
_SCOPE = re.compile(
    r"\b(?:branch|alternative|option|case)\s*(?:#|no[.]?\s*)?(?:[1-9][0-9]*|[A-Z])\b"
)


def words(s):
    return set(_TOKEN.findall(s.casefold())) - _STOP


def predicate(p):
    tail = re.split(r"\b(?:shall|must|should|will)\b", p.casefold(), maxsplit=1)
    if len(tail) < 2:
        return ""
    seq = [
        w
        for w in _TOKEN.findall(tail[1])
        if w not in _STOP and w not in {"also", "always", "only", "not", "able"}
    ]
    return seq[0] if seq else ""


def coordinated_fact(sentence, domain):
    # A repeated permission modal licences a second predicate with the same subject.
    def norm(s):
        return " ".join(s.casefold().strip(" .!?").split())

    for clause in re.split(r"(?<=[.!?])\s+|\n+", domain or ""):
        m = re.fullmatch(r"([^,;:]+?) (may|can) ([^,;:]+?) and \2 ([^,;:]+)", norm(clause))
        if m and not re.search(
            r"\b(not|never|unless|except|if|when|either|only if|nor|or)\b", norm(clause)
        ):
            if norm(sentence) in [f"{m[1]} {m[2]} {m[i]}" for i in [3, 4]]:
                return True
    return False


def classify(parent, kids, decl, domain, op, detail):
    from assumptions import declared_domain_fact

    p = words(parent)
    verb = predicate(parent)
    body = [words(c) for c in kids]
    out = []
    for a in decl:
        w = words(a)
        low = a.casefold()
        matched = [i + 1 for i, x in enumerate(body) if w & x]
        source = declared_domain_fact(a, parent, domain)
        reason = detail.get(a, "")
        if reason.startswith(("B1-literal", "B2-bridge")) or (p and p <= w):
            role = "direct"
        elif reason.startswith(("B1-loo", "B1-coalition")):
            role = "joint_alarm"
        elif op == "OR" and _SCOPE.search(a):
            role = "branch_only"
        elif source or (not reason and coordinated_fact(a, domain)):
            role = "domain"
        elif _NARROW.search(low) and p & w:
            role = "narrow"
        elif (_SYSTEM.search(low) and p & w) or (verb and verb in w and _GUARANTEE.search(low)):
            role = "system_as_fact"
        elif _GUARANTEE.search(low) or not verb or verb in w or not matched:
            role = "unresolved"
        elif _LINK.search(low):
            role = "link"
        elif _ENV.search(low):
            role = "environment"
        else:
            role = "unresolved"
        out.append(dict(role=role, children=matched, reason=reason))
    # Require full goal vocabulary, including an expressed action across clauses.
    # Mere topical coverage is not itself a joint witness.
    if verb and len(decl) > 1:
        now = [i for i, r in enumerate(out) if r["role"] not in ("direct", "branch_only", "narrow")]
        for i in now:
            if verb not in words(decl[i]) or not re.search(
                r"\b(?:already|always|automatically|guaranteed|therefore)\b", decl[i], re.I
            ):
                continue
            anchors = (
                words(decl[i])
                - p
                - {"already", "always", "automatically", "guaranteed", "therefore"}
            )
            tied = [j for j in now if j != i and anchors & words(decl[j]) and p & words(decl[j])]
            if tied and p <= set().union(*(words(decl[j]) for j in tied + [i])):
                for j in tied + [i]:
                    out[j]["role"] = "joint_witness"
    return out


def filter_roles(parent, kids, decl, domain, op, clean, isolated, detail):
    assert Counter(clean) + Counter(isolated) == Counter(decl)
    rs = classify(parent, kids, decl, domain, op, detail)
    flag = {"direct", "branch_only", "narrow", "system_as_fact", "joint_witness"}
    safe = {"domain", "link", "environment"}
    restore = bool(
        domain
        and isolated
        and op == "AND"
        and len(set(decl)) == len(decl)
        and all(r["role"] not in flag for r in rs)
        and all(
            r["role"] in safe and r["reason"].startswith("B1-single") and r["children"]
            for a, r in zip(decl, rs)
            if a in isolated
        )
    )
    keep = []
    block = []
    for a, r in zip(decl, rs):
        if r["role"] in flag or (a in isolated and not restore):
            block.append(a)
        else:
            keep.append(a)
    assert Counter(keep) + Counter(block) == Counter(decl)
    return keep, block
