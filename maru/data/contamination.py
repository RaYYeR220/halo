"""Train/eval overlap: slug joins (never LeetCode's numeric ids) and 8-word shingle containment, which also catches a
problem renamed or reworded under another slug."""

import re
from collections.abc import Iterable, Mapping

SHINGLE_SIZE = 8
DROP_THRESHOLD = 0.2


def shingles(text: str, n: int = SHINGLE_SIZE) -> set[str]:
    """Every run of ``n`` consecutive lowercase words (letters only) in ``text``."""
    words = re.findall(r"[a-z]+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def containment(a: set[str], b: set[str]) -> float:
    """The share of ``a``'s shingles that also occur in ``b`` (0 for an empty ``a``)."""
    return len(a & b) / len(a) if a else 0.0


def contamination_report(
    train: Mapping[str, str],
    eval_texts: Mapping[str, str],
    blocked_slugs: Iterable[str] = (),
    threshold: float = DROP_THRESHOLD,
) -> dict:
    """``train`` maps slug to problem text, ``eval_texts`` maps an eval id to its text. A train slug in
    ``blocked_slugs``, or one whose text an eval text contains at ``threshold`` or more, is in ``drop``."""
    eval_shingles = {eval_id: shingles(text) for eval_id, text in eval_texts.items()}
    index: dict[str, set[str]] = {}
    for eval_id, grams in eval_shingles.items():
        for gram in grams:
            index.setdefault(gram, set()).add(eval_id)

    blocked = set(blocked_slugs)
    slug_hits = sorted(slug for slug in train if slug in blocked)
    near: list[dict] = []
    max_containment: dict[str, float] = {}
    for slug, text in train.items():
        grams = shingles(text)
        candidates = set().union(*(index.get(gram, ()) for gram in grams))
        best_id, best = None, 0.0
        for eval_id in sorted(candidates):
            value = containment(grams, eval_shingles[eval_id])
            if value > best:
                best_id, best = eval_id, value
        max_containment[slug] = round(best, 4)
        if best >= threshold:
            near.append({"slug": slug, "eval_id": best_id, "containment": round(best, 4)})
    near.sort(key=lambda hit: (-hit["containment"], hit["slug"]))
    return {
        "threshold": threshold,
        "shingle_size": SHINGLE_SIZE,
        "n_train": len(train),
        "n_eval": len(eval_texts),
        "slug_hits": slug_hits,
        "near_duplicates": near,
        "drop": sorted(set(slug_hits) | {hit["slug"] for hit in near}),
        "max_containment": max_containment,
    }
