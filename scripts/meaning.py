"""Optional second opinion for passage pairs. No change to source retrieval or risk."""

import argparse
import re
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.benchmark import CHECKSUMS, confusion, key, rows
from src.models import ROOT, encoder
from src.prepare import normalize
from src.report import write_json

TRAIN_HASH = "61fd41301e0e244b0420c4350a170c8e7cf64740335fc875a4af2d79af0df0af"


def features(a, b, cosine):
    """Symmetric word, number and name features complement sentence vectors."""
    x, y = [re.findall(r"\w+", normalize(t)) for t in (a, b)]

    def iou(s, t):
        return len(s & t) / max(1, len(s | t))

    def numbers(t):
        return set(re.findall(r"\d+(?:[.,]\d+)*", t))

    def names(t):
        return set(re.findall(r"\b[A-Z][a-zA-Z]+\b", t))

    def bigrams(t):
        return set(zip(t, t[1:]))

    def negative(t):
        return bool(re.search(r"\b(?:never|not|no|without)\b|n['’]t\b", t, re.I))

    digits_a, digits_b = numbers(a), numbers(b)
    return [
        float(cosine),
        iou(set(x), set(y)),
        iou(bigrams(x), bigrams(y)),
        min(len(x), len(y)) / max(1, len(x), len(y)),
        len(set(x) & set(y)) / max(1, min(len(set(x)), len(set(y)))),
        iou(names(a), names(b)),
        int(bool(digits_a | digits_b)),
        int(digits_a == digits_b),
        int(bool(digits_a and digits_b and not digits_a & digits_b)),
        iou(digits_a, digits_b),
        int(negative(a) != negative(b)),
    ]


def vectors(pairs):
    unique = list(dict.fromkeys(normalize(s) for pair in pairs for s in pair))
    embeddings = encoder().encode(
        unique, batch_size=64, normalize_embeddings=True, show_progress_bar=False
    )
    lookup = dict(zip(unique, embeddings))
    return np.asarray(
        [features(a, b, lookup[normalize(a)] @ lookup[normalize(b)]) for a, b in pairs]
    )


def inputs(records):
    return [(r["sentence1"], r["sentence2"]) for r in records]


def labels(records):
    return [r["label"] for r in records]


def audit_pairs(model, folder, output):
    """Annotate only semantic candidates. Do not erase exact wording or edit source reports."""
    import json

    items = []
    for path in sorted(folder.glob("*.*.json")):
        r = json.loads(path.read_text("utf8"))
        for group in ("peer_matches", "multimodal_matches", "external_matches"):
            for number, h in enumerate(r[group]):
                if h["method"] == "semantic":
                    items.append((path.name, group, number, h))
    checks = []
    if items:
        X = vectors([(h["query_passage"], h["matched_passage"]) for _, _, _, h in items])
        for (name, group, number, h), value in zip(items, model.predict_proba(X)[:, 1]):
            checks.append(
                dict(
                    report=name,
                    field=group,
                    index=number,
                    source=h["matched_file"],
                    cosine=h["similarity_score"],
                    agreement_score=round(float(value), 4),
                    review_for_changed_meaning=bool(value < 0.5),
                )
            )
    write_json(
        output,
        {
            "caution": "Experimental news-domain model. Index is zero-based. Inspect original quotations.",
            "checks": checks,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".sources")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--output", type=Path, default=ROOT / "local_reports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    CHECKSUMS["train"] = TRAIN_HASH
    train = rows(args.cache, "train")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(vectors(inputs(train)), labels(train))
    # Fixed 0.5 decision point. No labels from validation or test for fitting or selection.
    seen = {sentence for r in train for sentence in key(r)}
    result = {"train_count": len(train), "training_sha256": TRAIN_HASH, "cutoff": 0.5}
    for split in ("validation", "test"):
        data = rows(args.cache, split)
        decisions = model.predict(vectors(inputs(data))).astype(bool).tolist()
        result[split] = confusion(labels(data), decisions)
        isolated = [i for i, r in enumerate(data) if seen.isdisjoint(key(r))]
        result[split + "_without_seen_sentences"] = confusion(
            [data[i]["label"] for i in isolated], [decisions[i] for i in isolated]
        )
        seen.update(sentence for r in data for sentence in key(r))
    result["benchmark_seconds"] = round(time.perf_counter() - start, 3)
    write_json(args.output / "meaning.json", result)
    print(result, flush=True)
    audit_pairs(model, args.reports, args.output / "meaning_checks.json")


if __name__ == "__main__":
    main()
