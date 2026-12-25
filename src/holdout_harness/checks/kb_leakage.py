"""KB-leakage check.

Detects whether an agent-visible knowledge base, retrieval corpus or tool
fixture contains leaked holdout answers, holdout identifiers, or verbatim
holdout fragments.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from ..integrity import sha256_text
from .result import CheckResult
from .textnorm import ngrams, normalize, tokens

DEFAULT_FRAGMENT_WORDS = 8


def _contains_phrase(haystack_norm: str, needle_norm: str) -> bool:
    if not needle_norm:
        return False
    return f" {needle_norm} " in f" {haystack_norm} "


def check_kb_leakage(
    kb_docs: Iterable[str] | Mapping[str, str],
    *,
    holdout_answers: Iterable[str] = (),
    holdout_identifiers: Iterable[str] = (),
    holdout_texts: Iterable[str] = (),
    fragment_words: int = DEFAULT_FRAGMENT_WORDS,
    min_answer_chars: int = 3,
) -> CheckResult:
    """Scan agent-visible documents for holdout answers, ids and fragments.

    kb_docs:            list of documents, or mapping doc_id -> text.
    holdout_answers:    answer strings (sealed side; never echoed in findings).
    holdout_identifiers: item ids, subject ids, or other sealed identifiers.
    holdout_texts:      holdout prompts or reference texts; any run of
                        'fragment_words' consecutive words found verbatim in the
                        KB counts as a leaked fragment.
    """
    docs: dict[str, str] = (
        dict(kb_docs) if isinstance(kb_docs, Mapping) else {f"doc_{i}": d for i, d in enumerate(kb_docs)}
    )
    answers = [a for a in holdout_answers if len(normalize(str(a))) >= min_answer_chars]
    identifiers = [str(i) for i in holdout_identifiers if normalize(str(i))]
    frag_index: dict[tuple[str, ...], int] = {}
    for ti, text in enumerate(holdout_texts):
        for g in ngrams(normalize(text).split(), fragment_words):
            frag_index.setdefault(g, ti)

    findings: list[dict[str, Any]] = []
    for doc_id, text in docs.items():
        norm = normalize(text)
        doc_tokens = set(tokens(text))
        for ans in answers:
            if _contains_phrase(norm, normalize(str(ans))):
                findings.append({"doc": doc_id, "kind": "answer_string", "secret_sha256": sha256_text(normalize(str(ans)))})
        for ident in identifiers:
            id_norm = normalize(ident)
            hit = ident.casefold() in doc_tokens or _contains_phrase(norm, id_norm)
            if hit:
                findings.append({"doc": doc_id, "kind": "identifier", "secret_sha256": sha256_text(id_norm)})
        if frag_index:
            words = norm.split()
            seen: set[int] = set()
            for g in ngrams(words, fragment_words):
                if g in frag_index and frag_index[g] not in seen:
                    seen.add(frag_index[g])
                    findings.append({
                        "doc": doc_id,
                        "kind": "verbatim_fragment",
                        "holdout_text_index": frag_index[g],
                        "fragment_sha256": sha256_text(" ".join(g)),
                    })
    return CheckResult(
        name="kb_leakage",
        passed=not findings,
        findings=findings,
        stats={
            "n_docs": len(docs),
            "n_answers_checked": len(answers),
            "n_identifiers_checked": len(identifiers),
            "n_fragment_ngrams": len(frag_index),
            "fragment_words": fragment_words,
        },
    )
