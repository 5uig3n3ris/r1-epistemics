"""Answer extraction and correctness labelling (normalized alias match)."""
import re
import string

_PUNCT = set(string.punctuation)


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(c for c in s if c not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def extract_answer(text: str) -> str:
    """Return the text after </think> if present, else the whole text."""
    return text.split("</think>")[-1].strip()


def is_correct(pred: str, golds) -> bool:
    """True if any gold alias equals, or appears as a whole phrase in, the prediction."""
    p = normalize(pred)
    if not p:
        return False
    for g in golds:
        g = normalize(g)
        if g and (p == g or re.search(rf"\b{re.escape(g)}\b", p)):
            return True
    return False


def answer_from_ids(ids, end_id, decode, think: bool) -> str:
    """Extract the answer from generated token ids (pure function; ``decode`` maps ids -> str).

    Works on token ids rather than decoded text so it does not depend on whether the
    tokenizer strips ``</think>`` when decoding.

    - ``</think>`` present: answer = everything after its first occurrence.
    - absent and ``think=True`` (and the tokenizer has such a token): the trace was cut off
      by the token budget, so there is no answer -> "". Without this, the raw reasoning
      text would be graded (and clustered) as if it were the answer.
    - absent and ``think=False``: the whole generation is the answer.
    """
    ids = list(ids)
    if end_id is not None and end_id in ids:
        ids = ids[ids.index(end_id) + 1:]
    elif think and end_id is not None:
        return ""
    return decode(ids).strip()
