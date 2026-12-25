"""Generate fresh predictions before loading public source relationships. No fitting."""

import argparse
import hashlib
import itertools
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.config import settings
from src.engine import build
from src.models import ROOT
from src.report import write_json
from src.style import indicator

SAMPLES = ROOT / "sample_submissions"


def metrics(universe, expected, predicted):
    if not expected <= universe or not predicted <= universe:
        raise ValueError("Predictions or labels outside evaluation universe")
    tp, fp, fn = len(expected & predicted), len(predicted - expected), len(expected - predicted)
    tn = len(universe) - tp - fp - fn

    def ratio(a, b):
        return round(a / b, 4) if b else None

    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        false_positives=sorted(predicted - expected),
        false_negatives=sorted(expected - predicted),
    )


def word_error(reference, observed):
    gold, hyp = [re.findall(r"\w+", s.casefold()) for s in (reference, observed)]
    row = list(range(len(hyp) + 1))
    for i, a in enumerate(gold, 1):
        nxt = [i]
        for j, b in enumerate(hyp, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = nxt
    return {"edits": row[-1], "reference_words": len(gold), "wer": round(row[-1] / len(gold), 4)}


def pairs(p, e):
    peer = {tuple(sorted((name, h.source.doc))) for name, hits in p.items() for h in hits}
    external = {(name, h.source.doc) for name, hits in e.items() for h in hits}
    return peer, external


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    cfg = settings()
    start = perf_counter()
    batch = build(SAMPLES, ROOT / "reference_data", cfg)
    primary = pairs(*batch.predict(cfg))
    signals = {d.name: indicator(d, cfg) for d in batch.submissions}
    if any("error" in result for result in signals.values()):
        raise RuntimeError("Authorship scoring failed. Verify model setup.")
    styles = {name: result["value"] for name, result in signals.items()}
    initial = round(perf_counter() - start, 3)
    sweep = {
        str(t): pairs(*batch.predict(replace(cfg, threshold=t)))
        for t in (0.6, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    }
    eligible = [d for d in batch.submissions if styles[d.name] is not None]
    truth = json.loads((SAMPLES / "dataset_manifest.json").read_text("utf8"))
    records = {r["id"]: r for r in truth["submissions"]}
    docs = {d.name: d for d in batch.submissions}
    if len(records) != len(truth["submissions"]) or set(docs) != set(records):
        raise ValueError("Unexpected sample membership")
    for name, d in docs.items():
        expected = records[name]
        if d.status != expected["status"] or digest(SAMPLES / name) != expected["sha256"]:
            raise ValueError(f"Unexpected status or checksum for {name}")
        if "expected_warning" in expected and expected["expected_warning"] not in d.warnings:
            raise ValueError(f"Missing warning for {name}")
    skipped = {n for n, doc in docs.items() if doc.status != "ok"}
    records = {n: row for n, row in records.items() if n not in skipped}
    refs = truth["references"]
    if {d.name for d in batch.references} != set(refs):
        raise ValueError("Unexpected reference membership")
    for doc in batch.references:
        if (
            digest(ROOT / "reference_data" / doc.name) != refs[doc.name]["sha256"]
            or [b.text for b in doc.blocks] != refs[doc.name]["passages"]
        ):
            raise ValueError("Reference mismatch")
    peer_universe = set(itertools.combinations(sorted(records), 2))
    kb_universe = set(itertools.product(records, refs))
    gold = {}
    for a, b, kind in truth["peer_pairs"]:
        link = tuple(sorted((a, b)))
        if link in gold or link not in peer_universe:
            raise ValueError("Invalid or duplicate pair")
        gold[link] = kind
    for n, r in records.items():
        if r["peer_sources"] != {
            b if a == n else a: k for (a, b), k in gold.items() if n in (a, b)
        }:
            raise ValueError("Inconsistent source annotation")
    kb_gold = {(n, src) for n, r in records.items() for src in r["external_sources"]}

    def measure(prediction, names=records):
        peers = set(itertools.combinations(sorted(names), 2))
        external = set(itertools.product(names, refs))
        return {
            "peer": metrics(peers, set(gold) & peers, prediction[0]),
            "external": metrics(external, kb_gold & external, prediction[1]),
        }

    if not kb_gold <= kb_universe:
        raise ValueError("Unknown external reference")
    # Rerun the unmodified records in isolation, including a new template-frequency pass.
    historical = {n for n, r in records.items() if r["role"] == "published"}
    with TemporaryDirectory() as folder:
        for n in historical:
            shutil.copyfile(SAMPLES / n, Path(folder) / n)
        real = build(Path(folder), ROOT / "reference_data", cfg)
        if {d.name for d in real.submissions if d.status == "ok"} != historical:
            raise ValueError("Failed to process published subset")
        published = measure(pairs(*real.predict(cfg)), historical)
    eligible = [d for d in eligible if records[d.name]["role"] != "copy"]
    selected = {d.name for d in eligible}
    generated = {n for n in selected if records[n]["role"] == "llm"}
    stats = {
        "seconds_to_prediction": initial,
        "stages": batch.timings,
        "threshold": cfg.threshold,
        **measure(primary),
        "skipped": sorted(skipped),
        "published_only": published,
        "by_relationship": {
            k: {
                "found": sum(pair in primary[0] for pair in gold if gold[pair] == k),
                "total": list(gold.values()).count(k),
            }
            for k in sorted(set(gold.values()))
        },
        "sweep": {t: measure(p) for t, p in sweep.items()},
        "style": {
            "cutoff": cfg.ai_review,
            "scores": styles,
            "decisions": {n: r["decision"] for n, r in signals.items()},
            "abstained": sorted(n for n in records if styles[n] is None),
            "decision": metrics(selected, generated, {n for n in selected if signals[n]["review"]}),
        },
        "published_script_deviation": {
            n: word_error(records[n]["passages"][0], " ".join(b.text for b in doc.blocks))
            for n, doc in docs.items()
            if doc.kind == ".mp4"
        },
    }
    write_json(ROOT / "docs/metrics.json", stats)
    for key, val in stats.items():
        if key != "sweep":
            print(key, val)


if __name__ == "__main__":
    main()
