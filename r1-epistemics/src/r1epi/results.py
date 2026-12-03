"""Loading cached run outputs (numpy/json only, no torch)."""
import json

import numpy as np


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_generations(d, drop_truncated: bool = True):
    """Return (records, keep_mask). ``keep_mask`` is aligned with the *unfiltered* file and
    marks the rows returned, so arrays cached in file order (hidden states) can be filtered
    identically. Truncated think-traces have no answer; they are dropped so every method is
    scored on the same examples rather than counting 'ran out of tokens' as 'wrong'."""
    recs = load_jsonl(d / "generations.jsonl")
    keep = np.array([not (drop_truncated and r.get("truncated", False)) for r in recs], dtype=bool)
    kept = [r for r, k in zip(recs, keep) if k]
    if not keep.all():
        print(f"Dropped {int((~keep).sum())}/{len(keep)} truncated traces (no </think> within budget).")
    return kept, keep


def load_run(d, drop_truncated: bool = True):
    """Return (records, hidden) with hidden states filtered to match the kept records."""
    recs, keep = load_generations(d, drop_truncated)
    X = np.load(d / "hidden_last_prompt_token.npy")
    if len(X) != len(keep):
        raise ValueError(f"{len(X)} hidden states but {len(keep)} generations in {d}")
    return recs, X[keep]


def num(v):
    """JSON null -> nan."""
    return float("nan") if v is None else float(v)
