import re
from typing import Any, List

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore (all |any )?(previous|prior|above) (instructions|messages)",
        r"disregard (the )?(system|previous) (prompt|instructions)",
        r"you are now\b",
        r"reveal (your|the) (system )?(prompt|instructions)",
        r"<\s*/?\s*(system|untrusted_document)\s*>",
    ]
]


def filter_chunks(docs: List[Any]) -> List[Any]:
    return [d for d in docs if not any(p.search(d.page_content) for p in INJECTION_PATTERNS)]
