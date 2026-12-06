"""Data splits by specimen (no brain is in two splits).

hash(specimen) % 100: 0-69 train (Stage A), 70-79 series (never seen by Stage A: real series for the series
model), 80-89 val, 90-99 test. Until 2026-10-10 the 70-79 band was part of train; val and test are unchanged.
"""
from __future__ import annotations

import hashlib

from .heldout import HELDOUT_SPECIMENS


def split_of(specimen_id: int) -> str:
    if specimen_id in HELDOUT_SPECIMENS:
        return "heldout"
    h = int(hashlib.sha1(f"specimen{specimen_id}".encode()).hexdigest(), 16) % 100
    if h < 70:
        return "train"
    if h < 80:
        return "series"
    return "val" if h < 90 else "test"
