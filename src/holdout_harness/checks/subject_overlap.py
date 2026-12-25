"""Train/test subject-overlap check.

Detects entity, subject, patient, molecule or sample id overlap between the
train/dev splits and the holdout split, including overlap hidden behind alias
maps (for example the same molecule under two ids).
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, Mapping

from ..integrity import sha256_text
from .result import CheckResult


def canonical_subject(subject: str, aliases: Mapping[str, str] | None = None) -> str:
    s = unicodedata.normalize("NFKC", str(subject)).strip().casefold()
    if aliases:
        norm_aliases = {
            unicodedata.normalize("NFKC", k).strip().casefold(): unicodedata.normalize("NFKC", v).strip().casefold()
            for k, v in aliases.items()
        }
        seen = set()
        while s in norm_aliases and s not in seen:
            seen.add(s)
            s = norm_aliases[s]
    return s


def check_subject_overlap(
    train_subjects: Iterable[str],
    holdout_subjects: Iterable[str],
    *,
    dev_subjects: Iterable[str] = (),
    aliases: Mapping[str, str] | None = None,
) -> CheckResult:
    train = {canonical_subject(s, aliases) for s in train_subjects}
    dev = {canonical_subject(s, aliases) for s in dev_subjects}
    holdout_list = [canonical_subject(s, aliases) for s in holdout_subjects]
    holdout = set(holdout_list)
    findings = []
    for s in sorted(holdout & train):
        findings.append({"kind": "train_holdout_overlap", "subject_sha256": sha256_text(s)})
    for s in sorted((holdout & dev) - train):
        findings.append({"kind": "dev_holdout_overlap", "subject_sha256": sha256_text(s)})
    dupes = len(holdout_list) - len(holdout)
    if dupes:
        findings.append({"kind": "duplicate_holdout_subjects", "count": dupes})
    return CheckResult(
        name="train_test_subject_overlap",
        passed=not findings,
        findings=findings,
        stats={"n_train": len(train), "n_dev": len(dev), "n_holdout": len(holdout)},
    )
