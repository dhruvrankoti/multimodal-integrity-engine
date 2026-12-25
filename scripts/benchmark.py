"""Run the actual retrieval rules on published GLUE MRPC validation and test pairs."""

import argparse
import hashlib
import json
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq

from src.config import settings
from src.matching import Corpus
from src.models import MODELS, ROOT, encoder
from src.prepare import normalize, prepare
from src.report import write_json
from src.types import Block, Document

REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
CHECKSUMS = {
    "validation": "33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f",
    "test": "a623ed1cbdf445b11f8e249acbf649d7d3a5ee58c918554c40cbd8307e488693",
}
CUTOFFS = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def rows(cache, split):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"mrpc-{split}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/datasets/nyu-mll/glue/resolve/{REVISION}/mrpc/{split}-00000-of-00001.parquet"
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != CHECKSUMS[split]:
            raise ValueError("MRPC download checksum failed")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[split]:
        raise ValueError(f"Changed data in {path.name}")
    return pq.read_table(path).to_pylist()


def confusion(truth, pred):
    if len(truth) != len(pred) or set(truth) - {0, 1}:
        raise ValueError("Expect binary labels and one prediction per row")
    tp = sum(a == 1 and b for a, b in zip(truth, pred))
    tn = sum(a == 0 and not b for a, b in zip(truth, pred))
    fp = len(truth) - sum(truth) - tn
    fn = sum(truth) - tp

    def ratio(a, b):
        return round(a / b, 4) if b else None

    return dict(
        n=len(truth),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        specificity=ratio(tn, tn + fp),
        accuracy=ratio(tp + tn, len(truth)),
    )


def predict(records, cutoffs):
    """Prepare each two-file comparison separately. Share only the vector search."""
    model = encoder()
    cfg = settings()
    result = {t: [] for t in cutoffs}
    for i in range(0, len(records), 64):
        docs = {}
        windows = []
        links = []
        for j, row in enumerate(records[i : i + 64]):
            pair = [
                Document(f"{j}-{s}.docx", [Block(row["sentence" + str(s)], {"paragraph": 1})])
                for s in (1, 2)
            ]
            windows.extend(prepare(pair, model.tokenizer, cfg))
            docs.update((d.name, d) for d in pair)
            links.append(tuple(d.name for d in pair))
        corpus = Corpus(model, windows, [], cfg.batch_size)
        for t in cutoffs:
            hits = corpus.search(docs, replace(cfg, threshold=t))
            pairs = {tuple(sorted((a, h.source.doc))) for a, group in hits.items() for h in group}
            result[t].extend(p in pairs for p in links)
    return result


def key(r):
    return tuple(sorted(normalize(r[k]) for k in ("sentence1", "sentence2")))


def benchmark(cache):
    start = time.perf_counter()
    default = settings().threshold
    dev = rows(cache, "validation")
    pred = predict(dev, sorted(set(CUTOFFS) | {default}))
    sweep = {t: confusion([r["label"] for r in dev], v) for t, v in pred.items()}
    # Default is fixed. Only validation labels choose the comparison operating point.
    chosen = max(sweep, key=lambda t: (sweep[t]["recall"] + sweep[t]["specificity"], t))
    test = rows(cache, "test")
    out = predict(test, sorted({default, chosen}))
    gold = [r["label"] for r in test]
    dev_keys = {key(r) for r in dev}
    sentences = {s for pair in dev_keys for s in pair}
    shared = [i for i, r in enumerate(test) if sentences.intersection(key(r))]
    isolated = [i for i, r in enumerate(test) if not sentences.intersection(key(r))]

    def example_ids(a, b):
        return [test[i]["idx"] for i, val in enumerate(out[default]) if val == b and gold[i] == a][
            :10
        ]

    return dict(
        corpus="nyu-mll/glue/mrpc",
        revision=REVISION,
        sha256=CHECKSUMS,
        encoder_revision=MODELS["encoder"][1],
        default_threshold=default,
        validation_sweep={str(t): v for t, v in sweep.items()},
        validation_balanced_threshold=chosen,
        test_default=confusion(gold, out[default]),
        test_validation_choice=confusion(gold, out[chosen]),
        all_positive_baseline=confusion(gold, [True] * len(test)),
        shared_pairs=sum(key(r) in dev_keys for r in test),
        rows_sharing_sentence_with_validation=len(shared),
        test_disjoint_default=confusion(
            [gold[i] for i in isolated], [out[default][i] for i in isolated]
        ),
        false_positive_ids=example_ids(0, True),
        false_negative_ids=example_ids(1, False),
        elapsed_seconds=round(time.perf_counter() - start, 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".sources")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/mrpc.json")
    args = parser.parse_args()
    measurements = benchmark(args.cache)
    write_json(args.output, measurements)
    print(json.dumps(measurements, indent=2))
