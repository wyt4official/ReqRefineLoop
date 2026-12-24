"""Check a transferred quotation against its original evidence and its new use."""

import re


def supported_span(quote, child, evidence):
    if quote not in evidence:
        return None
    if quote in child:
        return quote
    if not quote.endswith(".") or len(quote) < 2 or not quote[-2].isalnum():
        return None
    stem = quote[:-1]
    # Match whole tokens only. A period within a number or identifier is not terminal.
    if not stem[0].isalnum() or not stem[-1].isalpha():
        return None
    pattern = r"(?<![\w.'’/-])" + re.escape(stem) + r"(?=$|[\s,;:!?])"
    if re.search(pattern, child) and re.search(
        r"(?<![\w.'’/-])" + re.escape(quote) + r"(?=$|\s)", evidence
    ):
        return stem
    return None
