"""Paired short-text evaluation. Topic matching is only for sampling benchmark prompts."""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from scripts.classifier import DOMAINS, cohorts, fingerprint, source
from src.config import settings
from src.models import ROOT, classifier, verifier
from src.prepare import WORDS
from src.report import write_json
from src.style import abstention, clean, corroborated, predict, score_text, weighted

# Only prompt text is used here. Neither scored answer participates in topic selection.
TOPIC = re.compile(
    r"\b(?:business(?:es)?|compan(?:y|ies)|corporat\w*|markets?|marketing|products?|employees?|"
    r"employers?|customers?|retail\w*|sales|revenue|profits?|investment\w*|financ\w*|costs?|"
    r"logistics|management|entrepreneur\w*|industr(?:y|ies)|firms?|startups?|vendor\w*|supplier\w*|inventory)\b",
    re.I,
)
GRID = (50, 70, 90, 95, 98, 99, 99.5, 99.8, 99.9, 99.95, 99.98, 99.99, 99.995)
BASE = 99.9


def excerpt(text, length):
    text = clean(text)
    words = list(WORDS.finditer(text))
    return text[: words[length].start()].strip() if len(words) > length else text


def pairs(folder):
    """One pair per source, excluding all prior validation, pilot and test rows."""
    data, keys, questions, seen = cohorts(folder, unused=True)
    prompts = {
        r["doc_id"].split("@")[0]: r["text"]
        for r in pq.read_table(source(folder, "human-chunk-1")).to_pylist()
    }
    models = list(data)[1:]
    used = set()
    samples = []

    def add(key, group, size, left, right):
        a, b = excerpt(left, size), excerpt(right, size)
        signatures = {fingerprint(a), fingerprint(b)}
        if len(signatures) < 2 or not signatures.isdisjoint(seen) or key in used:
            return False
        seen.update(signatures)
        used.add(key)
        samples.append((key, group, a, b))
        return True

    def length(key, short):
        code = int(fingerprint(key)[:8], 16)
        return 60 + code % 40 if short else 100 + code % 100

    def add_continuations(group, pool):
        for i, key in enumerate(pool):
            model = models[(i // 2) % len(models)]
            if not add(
                key, group, length(key, i % 2 == 0), data["human-chunk-2"][key], data[model][key]
            ):
                raise ValueError("Repeated HAP-E extract")

    for domain in DOMAINS:
        ids = sorted([k for k in keys if k.startswith(domain + "_")], key=fingerprint)
        business = {k for k in ids if len(set(TOPIC.findall(prompts[k].casefold()))) >= 3}
        regular = [k for k in ids if k not in business]
        topical = [k for k in ids if k in business]
        # Preserve the original sampling blocks and generator rotation of the pilot.
        add_continuations("development", regular[:360])
        add_continuations("development", regular[360:450])
        if domain != "fic":
            add_continuations("development", topical[:40])

    counts = Counter()
    lines = source(folder, "finance").read_text("utf8").splitlines()
    for r in sorted(map(json.loads, lines), key=lambda x: fingerprint(x["question"])):
        key = fingerprint(r["question"])
        if key in questions or not r["human_answers"] or not r["chatgpt_answers"]:
            continue
        a, b = r["human_answers"][0], r["chatgpt_answers"][0]
        if fingerprint(a) in seen or fingerprint(b) in seen:
            continue
        shortest = min(len(WORDS.findall(a)), len(WORDS.findall(b)))
        if shortest < 60:
            continue
        topic = bool(TOPIC.search(r["question"]))
        short = shortest < 100
        group = "finance" if topic else "validation"
        limit = 150 if topic else 350
        if counts[group, short] >= limit:
            continue
        if add(key, group, min(shortest, length(key, short)), a, b):
            counts[group, short] += 1
    if len(samples) != 2920:
        raise ValueError(f"Insufficient paired sources {counts}")
    # The initial experiment used all these sources. Retire them before final testing.
    samples = [(k, "development", a, b) for k, _, a, b in samples]
    for domain in DOMAINS:
        group = sorted((k for k in keys - used if k.startswith(domain + "_")), key=fingerprint)
        topical = [k for k in group if len(set(TOPIC.findall(prompts[k].casefold()))) >= 3]
        generic = [k for k in group if k not in topical]
        add_continuations("general", generic[:70])
        limit = {"acad": 80, "news": 40}.get(domain, 0)
        add_continuations("business", topical[:limit])
    accepted = 0
    for r in sorted(map(json.loads, lines), key=lambda x: fingerprint(x["question"])):
        key = fingerprint(r["question"])
        if key in used or key in questions or not TOPIC.search(r["question"]):
            continue
        if not r["human_answers"] or not r["chatgpt_answers"]:
            continue
        a, b = r["human_answers"][0], r["chatgpt_answers"][0]
        shortest = min(len(WORDS.findall(a)), len(WORDS.findall(b)))
        if shortest < 100 or fingerprint(a) in seen or fingerprint(b) in seen:
            continue
        if add(key, "finance", min(shortest, length(key, accepted % 2 == 0)), a, b):
            accepted += 1
            if accepted == 240:
                break
    if len(used) != 3560:
        raise ValueError(f"Insufficient unique sources: {len(used)}")
    return samples


def signals(text):
    if abstention(text, 60):
        return None, None
    primary = weighted(predict(text))
    return primary, weighted(predict(text, second=True)) if primary >= 50 else None


def original(row, short):
    return not short and row[0] is not None and row[0] >= BASE


def extra(row, gates):
    return corroborated(*row, gates)


def fit(rows, short):
    """Maximize additional detections with zero extra human alerts on development pairs."""
    controls = [a for a, b in rows if not original(a, short) and a[1] is not None]
    targets = [b for a, b in rows if not original(b, short) and b[1] is not None]
    candidates = []
    for first in GRID:
        if not short and first >= BASE:
            continue
        high = max((v for u, v in controls if u >= first), default=50)
        # Require at least one tenth of a point beyond observed human evidence.
        gates = (first, round(max(50, high) + 0.1, 3))
        hits = sum(extra(b, gates) for b in targets)
        if hits:
            candidates.append((hits, gates))
    return max(candidates)[1] if candidates else None


def compare(rows, short, gates):
    data = Counter()
    for a, b in rows:
        data["baseline_fp"] += int(original(a, short))
        data["baseline_tp"] += int(original(b, short))
        data["extra_fp"] += int(not original(a, short) and extra(a, gates))
        data["extra_tp"] += int(not original(b, short) and extra(b, gates))
        data["skipped_human"] += int(a[0] is None)
        data["skipped_generated"] += int(b[0] is None)
    return dict(pairs=len(rows), **data)


def evaluate(samples):
    result = {}
    for short in [True, False]:
        groups = {}
        for name in ("development", "general", "business", "finance"):
            subset = [
                (k, a, b)
                for k, g, a, b in samples
                if g == name and (len(WORDS.findall(a)) < 100) == short
            ]
            if any((len(WORDS.findall(b)) < 100) != short for _, a, b in subset):
                raise ValueError("Unpaired lengths")
            scored = [(signals(a), signals(b)) for _, a, b in subset]
            if name == "development":
                gates = fit(scored, short)
                print("Locked thresholds", short, gates, flush=True)
            groups[name] = compare(scored, short, gates)
            groups[name]["source_digest"] = hashlib.sha256(
                " ".join(k for k, _, _ in subset).encode()
            ).hexdigest()
            print(name, groups[name], flush=True)
        result["60-99" if short else "100-199"] = {"thresholds": gates, "groups": groups}
    return result


def complete_answers(folder, samples):
    """Separate check on complete finance answers. No clipping or paired-length filter."""
    excluded = {k for k, _, _, _ in samples}
    seen = {fingerprint(t) for row in samples for t in row[2:]}
    _, _, retired, _ = cohorts(folder, unused=True)
    excluded.update(retired)
    rows = sorted(
        map(json.loads, source(folder, "finance").read_text("utf8").splitlines()),
        key=lambda x: fingerprint(x["question"]),
    )
    for label, field in enumerate(["human_answers", "chatgpt_answers"]):
        for band in [60, 100]:
            selected = 0
            for row in rows:
                if fingerprint(row["question"]) in excluded or not row[field]:
                    continue
                text = clean(row[field][0])
                if fingerprint(text) in seen:
                    continue
                if band <= len(WORDS.findall(text)) < (100 if band == 60 else 200):
                    seen.add(fingerprint(text))
                    yield band, label, text
                    selected += 1
                    if selected == 225:
                        break


MAIL_DIGESTS = {
    "test": "dff0f917c2b64531f979c3fb3596e4d48a22576da2e3519b6c70fe6258b47c15",
    "train": "bfad0418f557b9f7431efcb43db1a3ee96332842bd6ceefcfc039b8cc8ff4e16",
    "validation": "e56639d30fe8a4935f6b20a85baed8f992915dfd12aac935590c170c22671478",
}


def emails(folder, split="test"):
    """Use the entire length-eligible AESLC test split. Never export mail content."""
    filename = f"{split}-00000-of-00001.parquet"
    path = folder / filename
    dataset = "Yale-LILY/aeslc/resolve/2305f2e63b68056f9b9037a3805c8c196e0d5581"
    if not path.exists():
        with urllib.request.urlopen(
            f"https://huggingface.co/datasets/{dataset}/data/{filename}", timeout=120
        ) as stream:
            path.write_bytes(stream.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != MAIL_DIGESTS[split]:
        raise ValueError("Changed AESLC data")
    seen = set()
    for text in pq.read_table(path, columns=["email_body"])["email_body"].to_pylist():
        text = clean(text)
        key = fingerprint(text)
        count = len(WORDS.findall(text))
        if 60 <= count < 200 and key not in seen:
            seen.add(key)
            yield 60 if count < 100 else 100, 0, text


def check_complete(items):
    """Exercise the shipped code on previously uncut answers and pre-LLM mail."""
    groups = {}
    cfg = settings()
    for band, label, text in items:
        key = "60-99" if band == 60 else "100-199"
        stats = groups.setdefault(key, Counter())
        result = score_text(text, cfg)
        primary = result["value"]
        baseline = band == 100 and primary is not None and primary >= BASE
        side = "generated" if label else "human"
        outcome = "tp" if label else "fp"
        stats[side] += 1
        stats["skipped_" + side] += int(primary is None)
        stats["baseline_" + outcome] += int(baseline)
        stats["final_" + outcome] += int(bool(result.get("review")))
        if baseline and not result["review"]:
            raise ValueError("Lost baseline alert")
    return groups


def reserved_pairs(folder, samples):
    """A confirmation split for the revised 60–99 rule, separate from both pilots."""
    data, keys, _, seen = cohorts(folder, unused=True)
    keys -= {k for k, _, _, _ in samples}
    seen.update(fingerprint(t) for _, _, a, b in samples for t in (a, b))
    models = list(data)[1:]
    prompts = {
        r["doc_id"].split("@")[0]: r["text"]
        for r in pq.read_table(source(folder, "human-chunk-1")).to_pylist()
    }
    counts = Counter()
    for key in sorted(keys, key=fingerprint):
        topic = len(set(TOPIC.findall(prompts[key].casefold()))) >= 3
        group = "business" if topic else "general"
        if counts[group] >= 120:
            continue
        model = models[counts[group] % len(models)]
        length = 60 + int(fingerprint(key)[:8], 16) % 40
        a, b = [excerpt(data[m][key], length) for m in ("human-chunk-2", model)]
        signatures = {fingerprint(a), fingerprint(b)}
        if len(signatures) != 2 or not signatures.isdisjoint(seen):
            continue
        if len(WORDS.findall(a)) != length or len(WORDS.findall(b)) != length:
            continue
        seen.update(signatures)
        counts[group] += 1
        yield key, group, a, b
        if sum(counts.values()) == 240:
            break
    if not counts["business"] or not counts["general"]:
        raise ValueError("Missing confirmation sources")


def short_validation(folder, samples, pilot):
    """Freeze the rule on development data, then count alerts on reserved sources."""
    seen = set()
    mail = {}

    def candidate(text):
        if abstention(text, 60):
            return None, None
        first = weighted(predict(text))
        return first, weighted(predict(text, second=True)) if first >= pilot[0] else None

    # Precedence keeps duplicates from the original test out of training.
    for split in ["test", "train", "validation"]:
        mail[split] = []
        for band, _, text in emails(folder, split):
            key = fingerprint(text)
            if key not in seen and band == 60:
                seen.add(key)
                mail[split].append(text)
    train = [candidate(t) for t in mail["train"]]
    ceiling = max((v for _, v in train if v is not None), default=0)
    gates = (100 - round((100 - BASE) / 10, 3), max(pilot[1], round(ceiling + 0.1, 3)))
    print("Revised short gates frozen", gates, len(train), flush=True)
    result = {"thresholds": gates, "training_verifier_max": ceiling, "mail": {}, "groups": {}}
    for split, texts in mail.items():
        values = train if split == "train" else [candidate(t) for t in texts]
        result["mail"][split] = {
            "human": len(values),
            "skipped": sum(a is None for a, _ in values),
            "pilot_fp": sum(extra(r, pilot) for r in values),
            "final_fp": sum(extra(r, gates) for r in values),
        }
        print(split, result["mail"][split], flush=True)
    new = list(reserved_pairs(folder, samples))
    for group in ["business", "general", "finance", "new_business", "new_general"]:
        pool = new if group.startswith("new_") else samples
        pairs_here = [
            (k, a, b)
            for k, g, a, b in pool
            if group.removeprefix("new_") == g and len(WORDS.findall(a)) < 100
        ]
        values = [(candidate(a), candidate(b)) for _, a, b in pairs_here]
        group_result = compare(values, True, gates)
        group_result["source_digest"] = hashlib.sha256(
            " ".join(k for k, _, _ in pairs_here).encode()
        ).hexdigest()
        result["groups"][group] = group_result
        print(group, group_result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".sources")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/business.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    classifier()[1].to(args.device)
    verifier()[1].to(args.device)
    data = pairs(args.cache)
    result = evaluate(data)
    result["pilot_short"] = result.pop("60-99")
    result["revised_short"] = short_validation(
        args.cache, data, result["pilot_short"]["thresholds"]
    )
    cfg = settings()
    for group, frozen in [
        ("revised_short", (cfg.short_primary, cfg.short_confirm)),
        ("100-199", (cfg.medium_primary, cfg.medium_confirm)),
    ]:
        if tuple(result[group]["thresholds"]) != frozen:
            raise ValueError(
                f"{group} calibration differs from the release. Check model revisions and numerical precision."
            )
    result["complete_finance"] = check_complete(complete_answers(args.cache, data))
    result["email"] = check_complete(emails(args.cache))
    write_json(args.output, result)
