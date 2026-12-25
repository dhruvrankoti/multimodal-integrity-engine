"""Evidence-first JSON and Markdown views. No access to fixture annotations."""

import csv
import html
import json
import re
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .config import Settings
from .engine import Batch
from .matching import Hit, coverage, credited_words
from .style import indicator
from .types import Chunk, Document
from .verbatim import excerpt


def clock(value: float) -> str:
    seconds, ms = divmod(round(value * 1000), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{ms:03}"


def passage(doc: Document, chunk: Chunk, prefix: str, clip=None):
    first, last = doc.atoms[chunk.ids[0]], doc.atoms[chunk.ids[-1]]
    start, end = excerpt(first, *clip) if clip else (first.start, last.end)
    loc = dict(first.block.location, start_char=start, end_char=end)
    if "segment" in loc:
        loc["timestamp"] = clock(loc["start_seconds"]) + " - " + clock(loc["end_seconds"])
    return first.block.text[start:end], {prefix + "_" + k: v for k, v in loc.items()}


def evidence(hit: Hit, docs: dict[str, Document]):
    query, source = docs[hit.query.doc], docs[hit.source.doc]
    quote, left = passage(query, hit.query, "query", hit.clip[:2] if hit.clip else None)
    match, right = passage(source, hit.source, "matched", hit.clip[2:] if hit.clip else None)
    caution = []
    if not hit.exact:
        if re.findall(r"\d+(?:\.\d+)?", quote) != re.findall(r"\d+(?:\.\d+)?", match):
            caution.append("Figures differ. Verify values and units.")
        negation = r"\b(?:no|never|not|without)\b|n['’]t\b"
        if bool(re.search(negation, quote, re.I)) != bool(re.search(negation, match, re.I)):
            caution.append("Negation differs. Check for opposing conclusions.")
    spans = [[a.start, a.end] for a in (query.atoms[i] for i in hit.supported)]
    if hit.clip:
        spans = [[left["query_start_char"], left["query_end_char"]]]
    return {
        "matched_file": source.name,
        "similarity_score": round(hit.cosine, 6),
        "method": "verbatim words"
        if hit.clip
        else ("normalized exact" if hit.exact else "semantic"),
        "review_notes": caution,
        "query_passage": quote,
        "matched_passage": match,
        "location": {**left, **right},
        "credited_query_spans": spans,
    }


def assess(
    doc: Document, peer, external, writing_review: bool | None, cfg: Settings, external_words=None
):
    if doc.status != "ok":
        return "UNAVAILABLE", "No score. " + ", ".join(doc.warnings)
    lead = max(peer or 0, external or 0)
    words = sum(a.words for a in doc.atoms)
    if external_words is None:
        external_words = words
    supported = max(
        (peer or 0) if words >= cfg.min_risk_words else 0,
        (external or 0) if external_words >= cfg.min_risk_words else 0,
    )
    risk = "LOW"
    if supported >= cfg.high_coverage:
        risk = "HIGH"
    elif supported >= cfg.medium_coverage:
        risk = "MEDIUM"
    elif lead > supported:
        risk = "REVIEW"
    elif words < cfg.min_risk_words:
        risk = "REVIEW" if lead else "INSUFFICIENT"
    message = f"{words} eligible words after peer filtering. "
    if lead:
        message += f"Strongest coverage is {lead}% against {'peers' if peer == lead else 'local references'}. Verify attribution and context."
    else:
        message += "No qualifying overlaps in the available sources."
    suppressed = sum(
        item.get("words", 0) for item in doc.excluded if item["reason"] == "common_text"
    )
    if suppressed:
        message += f" Excluded {suppressed} words shared across submissions."
    if risk in ("REVIEW", "INSUFFICIENT"):
        message += " Too little text for a reliable risk tier."
    if writing_review:
        message += " Writing classifier reached the review cutoff. Verify authorship independently."
    return risk, message


def report(doc, docs, peers, refs, cfg, kb_available, external_docs):
    query = external_docs[doc.name]
    peer = coverage(doc, peers)
    external = coverage(query, refs) if kb_available else None
    ai = indicator(doc, cfg)
    risk, message = assess(
        doc, peer, external, ai["review"], cfg, sum(a.words for a in query.atoms)
    )
    sources = {h.source.doc for h in peers}
    explanations = []
    if len(sources) >= 3 and any(item["reason"] == "common_text" for item in doc.excluded):
        explanations.append("possible_template_or_revision_family")
        message += " Multiple sources also share excluded text. Check for successive editions or a common template."
    cross = [h for h in peers if docs[h.source.doc].kind != doc.kind]
    same = [h for h in peers if docs[h.source.doc].kind == doc.kind]
    return {
        "document_id": doc.name,
        "status": doc.status,
        "total_integrity_risk": risk,
        "scores": {
            "peer_similarity_percentage": peer,
            "external_similarity_percentage": external,
            "ai_generated_probability": ai["value"],
        },
        "peer_matches": [evidence(h, docs) for h in same],
        "multimodal_matches": [evidence(h, docs) for h in cross],
        "external_matches": [evidence(h, external_docs) for h in refs],
        "explanations": message,
        "ai_indicator": ai,
        "excluded": doc.excluded,
        "eligible_words": sum(a.words for a in doc.atoms),
        "external_eligible_words": sum(a.words for a in query.atoms),
        "peer_matched_words": credited_words(doc, peers),
        "external_matched_words": credited_words(query, refs) if kb_available else None,
        "warnings": doc.warnings
        + explanations
        + ([ai["error"]] if "error" in ai else [])
        + ([] if kb_available else ["no_usable_references"]),
        "transcript": [
            dict(b.location, text=b.text) for b in doc.blocks if "segment" in b.location
        ],
    }


def label(loc, prefix):
    keys = (
        "page",
        "block",
        "block_end",
        "section",
        "table",
        "row",
        "column",
        "paragraph",
        "line",
        "audio_track",
        "timestamp",
    )
    parts = [
        f"{k.replace('_', ' ')} {loc[prefix + '_' + k]}" for k in keys if prefix + "_" + k in loc
    ]
    for table, row, col in reversed(loc.get(prefix + "_parent_cells", [])):
        parts.insert(1, f"parent table {table} row {row} column {col}")
    return " · ".join(parts)


def escape(text):
    return re.sub(
        r"([\\`*_{}\[\]<>|#~])", r"\\\1", html.escape(" ".join(text.split()), quote=False)
    )


def display(value, suffix="%"):
    return "n/a" if value is None else f"{value:.2f}{suffix}"


def writing_score(score, decision):
    if score is None:
        return "n/a"
    return f"{score:.3f} / 100 · {decision}"


def markdown(r):
    peer, external, ai = r["scores"].values()
    lines = [
        f"# {escape(r['document_id'])} · {r['total_integrity_risk']}",
        "",
        r["explanations"],
        "",
        "| Peer coverage | Local reference coverage | Writing classifier |",
        "|---:|---:|---:|",
        f"| {display(peer)} | {display(external)} | {writing_score(ai, r['ai_indicator']['decision'])} |",
        "",
        r["ai_indicator"]["reason"],
        "",
    ]
    if ai is not None:
        signal = r["ai_indicator"]
        n = len(signal["windows"])
        lines.extend(
            [
                signal["rule"]
                + f" · {signal['words']} words · {n} text window{'s' if n != 1 else ''} · "
                "This score does not affect the risk tier.",
                "",
            ]
        )
    if r["status"] == "ok":
        parts = [f"Peer words {r['peer_matched_words']}/{r['eligible_words']}"]
        if external is not None:
            parts.append(
                f"Reference words {r['external_matched_words']}/{r['external_eligible_words']}"
            )
        if r["eligible_words"] != r["external_eligible_words"]:
            parts.append("Peer template filtering does not affect reference coverage.")
        lines.extend([" · ".join(parts), ""])
    if r["warnings"]:
        lines.extend(["**Processing warnings**  " + ", ".join(r["warnings"]), ""])
    if r["peer_matches"] or r["multimodal_matches"] or r["external_matches"]:
        lines.extend(
            [
                "Sources are listed in descending order of their strongest match within each section.",
                "",
            ]
        )
    for field, title in [
        ("multimodal_matches", "Cross-format evidence"),
        ("peer_matches", "Peer evidence"),
        ("external_matches", "Local reference evidence"),
    ]:
        if r[field]:
            lines.extend(["## " + title, ""])
        for item in r[field]:
            loc = item["location"]
            metric = "word agreement" if item["method"] == "verbatim words" else "cosine"
            lines.extend(
                [
                    f"### {escape(item['matched_file'])} · {item['method']} · {metric} {item['similarity_score']:.3f}",
                    "",
                    "**Submission** · " + label(loc, "query"),
                    "",
                    "> " + escape(item["query_passage"]),
                    "",
                    "**Source** · " + label(loc, "matched"),
                    "",
                    "> " + escape(item["matched_passage"]),
                    "",
                ]
            )
            for note in item["review_notes"]:
                lines.extend(["**Check** · " + note, ""])
            if item["method"] == "semantic":
                credited = [
                    item["query_passage"][a - loc["query_start_char"] : b - loc["query_start_char"]]
                    for a, b in item["credited_query_spans"]
                ]
                if " ".join(" ".join(credited).split()) != " ".join(item["query_passage"].split()):
                    lines.extend(
                        ["**Counted toward coverage** · " + escape(" ".join(credited)), ""]
                    )
    lines.extend(
        [
            "Similarity alone does not establish copying or its direction. Check the originals before taking action.",
            "",
        ]
    )
    return "\n".join(lines)


def write_json(path: Path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def publish(batch: Batch, output: Path, cfg: Settings):
    start = perf_counter()
    output.mkdir(exist_ok=True, parents=True)
    peers, refs = batch.predict(cfg)
    docs = {d.name: d for d in batch.submissions + batch.references}
    external_docs = {d.name: d for d in batch.external_queries + batch.references}
    summaries = []
    matrix = {}
    for doc in batch.submissions:
        matches = peers.get(doc.name, [])
        r = report(
            doc,
            docs,
            matches,
            refs.get(doc.name, []),
            cfg,
            bool(batch.corpus.references),
            external_docs,
        )
        write_json(output / (doc.name + ".json"), r)
        (output / (doc.name + ".md")).write_text(markdown(r), encoding="utf8")
        summaries.append(
            {
                k: r[k]
                for k in ["document_id", "status", "total_integrity_risk", "scores", "warnings"]
            }
        )
        summaries[-1]["writing_decision"] = r["ai_indicator"]["decision"]
        matrix[doc.name] = {
            s.name: coverage(doc, [h for h in matches if h.source.doc == s.name])
            if s.name != doc.name and s.status == "ok"
            else None
            for s in batch.submissions
        }
    write_json(output / "similarity_matrix.json", matrix)
    with (output / "similarity_matrix.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)

        def safe(name):
            return "'" + name if name.lstrip().startswith(("=", "+", "@", "-")) else name

        writer.writerow(["query / source", *map(safe, matrix)])
        for name, row in matrix.items():
            writer.writerow([safe(name), *row.values()])
    failed = [s for s in summaries if s["status"] != "ok"]
    timings = {**batch.timings, "search_and_reports_seconds": round(perf_counter() - start, 3)}
    summary = {
        "files": len(summaries),
        "evaluated": len(summaries) - len(failed),
        "failed_or_skipped": failed,
        "reference_status": {
            d.name: {"status": d.status, "warnings": d.warnings} for d in batch.references
        },
        "peer_chunks": len(batch.corpus.peers),
        "reference_chunks": len(batch.corpus.references),
        "external_query_chunks": len(batch.corpus.reference_queries),
        "unique_embeddings": len(batch.corpus.vectors),
        "timings": timings,
        "settings": asdict(cfg),
        "documents": summaries,
    }
    write_json(output / "batch_summary.json", summary)
    rows = [
        "# Batch review",
        "",
        f"{summary['evaluated']} of {len(summaries)} files scored. "
        "Coverage runs from the row document to its sources.",
        "",
        "Writing scores are uncalibrated. See each report for its review rule. A low score cannot establish human authorship.",
        "",
        "| Document | Risk | Peers | References | Writing classifier | Warnings |",
        "|---|---|---:|---:|---:|---|",
    ]
    from urllib.parse import quote

    for s in summaries:
        name = s["document_id"]
        p, e, a = s["scores"].values()
        rows.append(
            f"| [{escape(name)}]({quote(name)}.md) | {s['total_integrity_risk']} | {display(p)} | "
            f"{display(e)} | {writing_score(a, s['writing_decision'])} | {', '.join(s['warnings'])} |"
        )
    rows.extend(
        [
            "",
            "[Directional matrix](similarity_matrix.csv) · [Run statistics](batch_summary.json)",
            "",
        ]
    )
    (output / "batch_summary.md").write_text("\n".join(rows), encoding="utf8")
    return summary
