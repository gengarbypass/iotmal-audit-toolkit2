"""Convert chronological WSL syscall names to the frozen file-level STRACE input."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent
WINDOW = 20


def _names(columns):
    columns = list(columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Supply the frozen model's ordered unique feature columns")
    if not all(c.startswith("st_Call_") for c in columns):
        raise ValueError("Input names must be frozen feature columns starting with st_Call_")
    return [c.removeprefix("st_Call_") for c in columns]


def _allowed(model_names, vocabulary):
    if vocabulary == "model_union":
        return set(model_names)
    if vocabulary == "release_x86":
        saved = json.loads((DIRECTORY/"release_x86_vocabulary.json").read_text(encoding="utf8"))
        return set(saved["syscalls"]).intersection(model_names)
    raise ValueError("vocabulary must be model_union or release_x86")


def coverage(names, columns, *, vocabulary="model_union"):
    """Count event coverage before any dropping or ABI-name substitution."""
    occurrences = Counter(names)
    allowed = _allowed(_names(columns), vocabulary)
    return {"events":sum(occurrences.values()),
            "mapped":sum(n for syscall,n in occurrences.items() if syscall in allowed),
            "unmapped_by_name":{s:occurrences[s] for s in sorted(occurrences) if s not in allowed}}


def encode(names, columns, *, vocabulary="model_union", unknown="keep_position"):
    """Return the ordered float32 input (one feature vector) for one binary.

    Each named syscall occupies one chronological position. The provider's
    Call_* row counts occurrences among the last 20 events, including its own.
    An event at index i therefore survives in min(20, N-i) retained row sums.
    keep_position leaves names outside the selected schema on the timeline.
    drop instead removes them before rolling, as a preprocessing sensitivity.
    """
    model_names = _names(columns)
    allowed = _allowed(model_names, vocabulary)
    ordered = list(names)
    if not ordered or any(not isinstance(x,str) or not x for x in ordered):
        raise ValueError("Expected a nonempty chronological sequence of named syscall events")
    if unknown == "drop":
        ordered = [x for x in ordered if x in allowed]
    elif unknown != "keep_position":
        raise ValueError("unknown must be keep_position or drop")
    indexes = {name:i for i,name in enumerate(model_names) if name in allowed}
    total = np.zeros(len(model_names), dtype=np.float64)
    n = len(ordered)
    for i,name in enumerate(ordered):
        j = indexes.get(name)
        if j is not None:
            total[j] += min(WINDOW,n-i)
    # The previous training ETL casts the aggregated counts to float32 before log1p.
    return np.log1p(total.astype(np.float32))
