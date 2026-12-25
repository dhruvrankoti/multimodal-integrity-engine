"""Reproduce the writing benchmark. Measure the original single-model policy."""

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from statistics import mean, pstdev

import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from scripts.benchmark import confusion
from src.config import settings
from src.models import MODELS, ROOT, classifier, require
from src.prepare import normalize, prepare
from src.report import write_json
from src.style import abstention, clean, predict, weighted
from src.types import Block, Document

HAPE = "browndw/human-ai-parallel-corpus/resolve/b514ff64988d9e322fd81c5d70d69a38e78491f5/text_data"
HC3 = "Hello-SimpleAI/HC3/resolve/4d0ff18143b5a7e1b1e79beb540c04549d1e59d3"
LOCK = {
    "human-chunk-2": "b7ed790d63636f75ff002eb4ed21c6ffa142847f372530960946b09ebd751ad7",
    "gpt-4o-2024-08-06": "b837daf6b0c976cfc7e118128265f838fd3c47e6081d1620b90f10be8aa5dc7b",
    "llama-3-8B-Instruct": "83f87cfa4da8adf98b9703539f416c81f96c5be66000365e0012646b69d4939d",
    "gpt-4o-mini-2024-07-18": "c14dfda8d2a382a2f1278e105093a65bc56de5e64a7e2df5aa0fabe898677420",
    "finance": "72e3a439714c4693e115f8ad0b917988688abc07acba8de812198cb13cd5d72e",
    "human-chunk-1": "6c97cf8cf167fa8515ffba7dd6433df061e91cc152b139e6b345cd3fa9fe1232",
}
GRID = (50, 60, 70, 80, 85, 90, 95, 97, 98, 99, 99.5, 99.9, 99.95, 99.99, 99.995, 99.999, 100)
DOMAINS = ("acad", "blog", "fic", "news")


def source(folder, name):
    corpus, filename = (
        (HC3, "finance.jsonl") if name == "finance" else (HAPE, f"hape-text_{name}.parquet")
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if not path.exists():
        url = f"https://huggingface.co/datasets/{corpus}/{filename}"
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != LOCK[name]:
            raise ValueError(f"Unexpected download for {name}")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != LOCK[name]:
        raise ValueError(f"Changed benchmark source {path}")
    return path


def fingerprint(s):
    return hashlib.sha256(normalize(s).encode()).hexdigest()


def cohorts(folder, *, unused=False):
    human, *generators = [k for k in LOCK if k not in {"finance", "human-chunk-1"}]
    texts = {}
    for name in (human, *generators):
        rows = pq.read_table(source(folder, name)).to_pylist()
        texts[name] = {r["doc_id"].split("@")[0]: r["text"] for r in rows}
        if len(texts[name]) != len(rows) or texts[name].keys() != texts[human].keys():
            raise ValueError("Unpaired or duplicate HAP-E source")
    # Reserve the first five archive records used to smoke-test the tokenizer.
    keys = list(texts[human])[5:]
    seen = set()
    groups = {"validation": [], "pilot": [], "test": [], "finance": []}

    def unique(left, right):
        hashes = {fingerprint(left), fingerprint(right)}
        if len(hashes) < 2 or not seen.isdisjoint(hashes):
            return False
        seen.update(hashes)
        return True

    for domain in DOMAINS:
        ids = iter(sorted((k for k in keys if k.startswith(domain + "_")), key=fingerprint))
        for split, models, count in [
            ("validation", generators[:2], 30),
            ("pilot", generators, 40),
            ("test", generators, 40),
        ]:
            for model in models:
                added = 0
                for key in ids:
                    a, b = texts[human][key], texts[model][key]
                    if unique(a, b):
                        groups[split].append((key, domain, model, a, b))
                        added += 1
                        if added == count:
                            break
                if added != count:
                    raise ValueError(f"Too few {domain} records")
    finance = source(folder, "finance").read_text("utf8").splitlines()
    questions = set()
    for row in sorted(map(json.loads, finance), key=lambda r: fingerprint(r["question"])):
        q = fingerprint(row["question"])
        if not row["human_answers"] or not row["chatgpt_answers"] or q in questions:
            continue
        a, b = row["human_answers"][0], row["chatgpt_answers"][0]
        if min(len(a.split()), len(b.split())) >= 100 and unique(a, b):
            if len(questions) >= 200:  # reserve the initial finance pilot
                groups["finance"].append((q, "finance", "ChatGPT", a, b))
            questions.add(q)
            if len(questions) == 400:
                break
    if len(questions) != 400:
        raise ValueError("Too few eligible HC3 pairs")
    if unused:
        taken = {row[0] for group in groups.values() for row in group}
        return texts, set(keys) - taken, questions, seen
    # Freeze the pilot partition so new runs cannot silently reuse its sources.
    groups.pop("pilot")
    return groups


def prefixes(pairs):
    return [
        (k, d, m, " ".join(a.split()[:120]), " ".join(b.split()[:120])) for k, d, m, a, b in pairs
    ]


def legacy(text, tokenizer):
    """Original sentence-regularity heuristic, for comparison only."""
    doc = Document("text.docx", blocks=[Block(text, {})])
    prepare([doc], tokenizer, settings(), peer=False)
    atoms = [a for a in doc.atoms if a.words >= 5]
    lengths = [a.words for a in atoms]
    if len(lengths) < 5 or sum(lengths) < 60:
        return None
    regular = max(0, 1 - pstdev(lengths) / mean(lengths) / 0.60)
    repeat = 1 - len({tuple(a.clean.split()[:2]) for a in atoms}) / len(atoms)
    words = (
        "moreover,",
        "furthermore,",
        "additionally,",
        "in conclusion,",
        "consequently,",
        "therefore,",
    )
    markers = sum(a.clean.startswith(words) for a in atoms) / len(atoms)
    return round(100 * (0.60 * regular + 0.20 * min(1, 3 * repeat) + 0.20 * min(1, 3 * markers)), 2)


def measure(rows, cutoff, field="score"):
    labels = [r["label"] for r in rows if r[field] is not None]
    scores = [r[field] for r in rows if r[field] is not None]
    result = confusion(labels, [v >= cutoff for v in scores])
    result["auc"] = (
        round(float(roc_auc_score(labels, scores)), 4) if len(set(labels)) == 2 else None
    )
    result["abstained"] = len(rows) - len(scores)
    return result


def choose(validation):
    """Choose the lowest listed cutoff meeting the empirical 2% false-alert budget."""
    negatives = [r["score"] for r in validation if r["label"] == 0 and r["score"] is not None]
    for cutoff in GRID:
        if negatives and sum(v >= cutoff for v in negatives) <= 0.02 * len(negatives):
            return cutoff
    raise ValueError("No threshold satisfies the validation budget")


def baseline(text):
    text = clean(text)
    return None if abstention(text, 100) else weighted(predict(text))


def benchmark(folder: Path, device="cpu"):
    start = time.perf_counter()
    classifier()[1].to(device)
    tokenizer = AutoTokenizer.from_pretrained(require("encoder"), local_files_only=True)
    groups = cohorts(folder)
    result = {"model": MODELS["authorship"][:2], "device": device}

    def evaluate(pairs):
        rows = []
        for _, domain, model, a, b in pairs:
            for label, text in enumerate((a, b)):
                rows.append(
                    dict(
                        domain=domain,
                        model=model,
                        label=label,
                        score=baseline(text),
                        old=legacy(text, tokenizer),
                    )
                )
        return rows

    dev = evaluate(groups["validation"])
    short_dev = evaluate(prefixes(groups["validation"]))
    # One conservative policy, checked by genre and on short excerpts.
    required = {d: choose([r for r in dev if r["domain"] == d]) for d in DOMAINS}
    required["short"] = choose(short_dev)
    cutoff = max(required.values())
    result["validation_cutoffs"] = required
    result["short_validation"] = measure(short_dev, cutoff)
    result["cutoff"] = cutoff
    result["validation"] = measure(dev, cutoff)
    result["validation_sweep"] = {str(t): measure(dev, t) for t in GRID}
    print("Frozen validation cutoff", cutoff, result["validation"], flush=True)
    # Reuse a subset only for a paired sensitivity check, never as independent cases.
    groups["short"] = prefixes(groups["test"][::4])
    for split in ("test", "finance", "short"):
        rows = evaluate(groups[split])
        common = [r for r in rows if r["old"] is not None and r["score"] is not None]
        result[split] = {
            "classifier": measure(rows, cutoff),
            "old_method": measure(rows, 70, "old"),
            "original_policy_on_same_texts": measure(rows, choose(dev)),
            "classifier_on_common_subset": measure(common, cutoff),
            "old_on_common_subset": measure(common, 70, "old"),
            "pair_id_digest": fingerprint(" ".join(p[0] for p in groups[split])),
        }
        print(split, result[split]["classifier"], flush=True)
        if split == "test":
            for key in ("model", "domain"):
                result["by_" + key] = {
                    group: measure([r for r in rows if r[key] == group], cutoff)
                    for group in sorted({r[key] for r in rows})
                }
    result["seconds"] = round(time.perf_counter() - start, 3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".sources")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/classifier.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    stats = benchmark(args.cache, args.device)
    write_json(args.output, stats)
    if stats["cutoff"] != settings().ai_review:
        print("Reproduced cutoff differs from config. Compare classifier versions and runtime.")
