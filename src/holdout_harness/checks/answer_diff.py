"""Plain-text answer-diff check.

Detects answer-revealing surface cues between the agent-visible holdout prompt
text (and its options) and the sealed answer:

  leaked_answer_in_prompt  the answer string appears in the prompt text
  reference_text_in_prompt sealed reference text overlaps the prompt verbatim
  length_cue               the correct option is uniquely longest or shortest
                           by a clear margin
  formatting_cue           the correct option has unique casing, punctuation,
                           markup or trailing whitespace
  keyword_marker           an option carries a label-like marker
                           (e.g. an all-caps harness marker in a table field)
  positional_cue           dataset-level: the correct option sits at one
                           position far more often than chance
"""

from __future__ import annotations

import re
import string
from typing import Any, Iterable, Mapping, Sequence

from ..integrity import sha256_text
from .result import CheckResult
from .textnorm import ngrams, normalize

MARKER_RE = re.compile(r"(?:^|[\t,;|(\[])\s*(SPIKED(?:_CAUSAL)?|CORRECT|ANSWER|LABEL)\s*(?:$|[\t,;|)\]])")


def _formatting_signature(option: str) -> tuple[Any, ...]:
    stripped = option.strip()
    letters = [c for c in stripped if c.isalpha()]
    return (
        bool(letters) and all(c.isupper() for c in letters),
        "**" in option or "__" in option or option.strip().startswith("*"),
        stripped[-1:] if stripped[-1:] in string.punctuation else "",
        option != stripped,
        stripped[:1].isupper() if stripped else False,
    )


def check_answer_diff(
    items: Iterable[Mapping[str, Any]],
    answer_key: Mapping[str, Any],
    *,
    length_margin: float = 0.5,
    positional_threshold: float = 0.6,
    min_items_for_positional: int = 4,
    reference_fragment_words: int = 6,
) -> CheckResult:
    """Check each holdout prompt for answer-revealing surface differences.

    items: mappings with 'item_id', 'prompt' and optional 'options' (list of
           option strings as shown to the agent).
    answer_key: item_id -> answer. For multiple choice the answer may be the
           option text or the integer option index.
    """
    findings: list[dict[str, Any]] = []
    positions: list[int] = []
    n_items = 0
    for item in items:
        n_items += 1
        iid = item["item_id"]
        prompt = str(item.get("prompt", ""))
        options: Sequence[str] = [str(o) for o in item.get("options", []) or []]
        if iid not in answer_key:
            findings.append({"item_id": iid, "kind": "missing_answer"})
            continue
        answer = answer_key[iid]
        answer_text = str(answer)

        correct_idx: int | None = None
        if options:
            if isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < len(options):
                correct_idx = answer
            else:
                matches = [i for i, o in enumerate(options) if normalize(o) == normalize(answer_text)]
                correct_idx = matches[0] if len(matches) == 1 else None
            if correct_idx is not None:
                answer_text = options[correct_idx]
                positions.append(correct_idx)

        ans_norm = normalize(answer_text)
        if len(ans_norm) >= 3 and f" {ans_norm} " in f" {normalize(prompt)} ":
            findings.append({"item_id": iid, "kind": "leaked_answer_in_prompt", "secret_sha256": sha256_text(ans_norm)})

        ref = item.get("reference_text") or answer_key.get(f"{iid}::reference_text")
        if ref:
            shared = ngrams(normalize(prompt).split(), reference_fragment_words) & ngrams(
                normalize(str(ref)).split(), reference_fragment_words
            )
            if shared:
                findings.append({"item_id": iid, "kind": "reference_text_in_prompt", "n_shared_fragments": len(shared)})

        if options and correct_idx is not None and len(options) >= 3:
            lens = [len(o.strip()) for o in options]
            others = [l for i, l in enumerate(lens) if i != correct_idx]
            c = lens[correct_idx]
            if c > max(others) and (c - max(others)) >= max(3, length_margin * max(others)):
                findings.append({"item_id": iid, "kind": "length_cue", "direction": "longest"})
            elif c < min(others) and (min(others) - c) >= max(3, length_margin * c):
                findings.append({"item_id": iid, "kind": "length_cue", "direction": "shortest"})

            sigs = [_formatting_signature(o) for o in options]
            other_sigs = [s for i, s in enumerate(sigs) if i != correct_idx]
            if sigs[correct_idx] not in other_sigs and len(set(other_sigs)) == 1:
                findings.append({"item_id": iid, "kind": "formatting_cue"})

        for i, o in enumerate(options or [prompt]):
            if MARKER_RE.search(o):
                findings.append({"item_id": iid, "kind": "keyword_marker", "option_index": i if options else None})

    if len(positions) >= min_items_for_positional:
        top = max(set(positions), key=positions.count)
        share = positions.count(top) / len(positions)
        if share >= positional_threshold:
            findings.append({
                "item_id": "*",
                "kind": "positional_cue",
                "position": top,
                "share": round(share, 3),
            })

    return CheckResult(
        name="plain_text_answer_diff",
        passed=not findings,
        findings=findings,
        stats={"n_items": n_items, "n_multiple_choice": len(positions)},
    )
