"""These tests run actual ST, FAISS and ASR. No network or synthetic predictions."""

import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter

import jsonschema
import numpy as np
import pytest

from src.config import settings
from src.engine import build
from src.ingest import FORMATS
from src.matching import Corpus, coverage
from src.models import ROOT, encoder
from src.prepare import prepare, scoring_blocks
from src.report import publish
from src.types import Block, Document

pytestmark = pytest.mark.integration
SAMPLES = ROOT / "sample_submissions"
CFG = settings()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("audit")
    batch = build(SAMPLES, ROOT / "reference_data", CFG)
    summary = publish(batch, root, CFG)
    reports = {d.name: load(root / (d.name + ".json")) for d in batch.submissions}
    return root, batch, summary, reports


def test_manifest_and_files():
    m = load(SAMPLES / "dataset_manifest.json")
    assert len(m["peer_pairs"]) == 11
    assert Counter(s["type"] for s in m["submissions"]) == {"pdf": 6, "docx": 7, "mp4": 2}
    assert {s["id"] for s in m["submissions"]} == {
        p.name for p in SAMPLES.iterdir() if p.suffix in FORMATS
    }
    for s in m["submissions"]:
        path = SAMPLES / s["id"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == s["sha256"]
        if s["type"] == "mp4":
            seconds = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "csv=p=0",
                    str(path),
                ]
            )
            assert 10 <= float(seconds) <= 30


def test_all_reports_schema_and_matrix(run):
    root, batch, summary, docs = run
    assert (summary["files"], summary["evaluated"]) == (15, 14)
    matrix = load(root / "similarity_matrix.json")
    schema = load(ROOT / "docs/report.schema.json")
    assert set(matrix) == set(docs)
    for name, r in docs.items():
        jsonschema.validate(r, schema)
        signal = r["ai_indicator"]
        assert signal["value"] == r["scores"]["ai_generated_probability"]
        assert "error" not in signal
        if signal["value"] is not None:
            direct = signal["words"] >= 100 and signal["value"] >= CFG.ai_review
            confirmation = signal.get("confirmation")
            confirmed = confirmation is not None and confirmation["value"] >= confirmation["cutoff"]
            assert signal["review"] == (direct or confirmed)
            assert (signal["decision"] == "review") == signal["review"]
            summary_row = next(x for x in summary["documents"] if x["document_id"] == name)
            assert summary_row["writing_decision"] == signal["decision"]
            length = sum(w["tokens"] for w in signal["windows"])
            assert length == signal["tokens"]
            weighted = sum(w["tokens"] * w["score"] for w in signal["windows"]) / length
            assert signal["value"] == pytest.approx(weighted, abs=0.0011)
        else:
            assert signal["review"] is None
        assert (root / (name + ".md")).stat().st_size > 50
        assert set(matrix[name]) == set(docs)
        assert matrix[name][name] is None
        for match in r["peer_matches"] + r["multimodal_matches"]:
            assert match["matched_file"] != name
            assert matrix[name][match["matched_file"]] > 0
    assert matrix["labor.mp4"]["labor.pdf"] > 50
    assert 0 < matrix["labor.pdf"]["labor.mp4"] < 30
    assert all(np.isclose(np.linalg.norm(v), 1) for v in batch.corpus.vectors.values())


def test_reconstruct_scores_from_published_quotes(run):
    """Recount word positions from report JSON without using the detector's union."""
    root, _, _, docs = run
    matrix = load(root / "similarity_matrix.json")
    for name, row in docs.items():
        if row["status"] != "ok":
            continue
        for signal, matches, denominator in [
            ("peer", row["peer_matches"] + row["multimodal_matches"], row["eligible_words"]),
            ("external", row["external_matches"], row["external_eligible_words"]),
        ]:
            per_source = {}
            for hit in matches:
                loc = hit["location"]
                block = tuple(
                    sorted(
                        (k, v)
                        for k, v in loc.items()
                        if k.startswith("query_") and not k.endswith("_char")
                    )
                )
                target = per_source.setdefault(hit["matched_file"], set())
                for start, end in hit["credited_query_spans"]:
                    assert loc["query_start_char"] <= start < end <= loc["query_end_char"]
                    for word in re.finditer(r"\w+(?:['’-]\w+)*", hit["query_passage"]):
                        offset = loc["query_start_char"] + word.start()
                        if start <= offset < end:
                            target.add((block, offset))
            count = len(set().union(*per_source.values()))
            assert count == row[signal + "_matched_words"]
            assert (
                round(100 * count / denominator, 2)
                == row["scores"][signal + "_similarity_percentage"]
            )
            if signal == "peer":
                for other, score in matrix[name].items():
                    if other != name and docs[other]["status"] == "ok":
                        assert score == round(100 * len(per_source.get(other, ())) / denominator, 2)


@pytest.mark.parametrize(
    "name,source,location,number",
    [
        ("labor.mp4", "labor.pdf", "matched_page", 1),
        ("middle.mp4", "middle.docx", "matched_paragraph", 3),
    ],
)
def test_real_video_citations(run, name, source, location, number):
    docs = run[3]
    report = docs[name]
    assert len(report["transcript"]) >= 3 and report["multimodal_matches"]
    for match in report["multimodal_matches"]:
        assert match["matched_file"] == source
        loc = match["location"]
        assert loc[location] == number and loc["query_audio_track"] == 1
        assert 0 <= loc["query_start_seconds"] < loc["query_end_seconds"] <= 29.1
    assert docs[source]["multimodal_matches"][0]["location"]["matched_timestamp"]


def test_official_summary_against_full_address(run):
    hits = run[3]["parks-brief.docx"]["peer_matches"]

    def jaccard(hit):
        a, b = (
            set(re.findall(r"\w+", hit[k].casefold())) for k in ("query_passage", "matched_passage")
        )
        return len(a & b) / len(a | b)

    assert any(
        h["method"] == "semantic"
        and h["matched_file"] == "parks.docx"
        and jaccard(h) < 0.35
        and h["location"]["query_paragraph"] == 1
        and h["similarity_score"] > 0.80
        for h in hits
    )


def test_assessment_controls(run):
    root, _, summary, reports = run
    [failure] = summary["failed_or_skipped"]
    assert failure["document_id"] == "empty.pdf" and failure["warnings"] == ["empty_file"]
    assert all(v is None for v in failure["scores"].values())
    matrix = load(root / "similarity_matrix.json")
    a, b = "parks-brief.docx", "parks-copy.docx"
    assert (SAMPLES / a).read_bytes() == (SAMPLES / b).read_bytes()
    assert matrix[a][b] == matrix[b][a] == 100
    assert reports[a]["ai_indicator"] == reports[b]["ai_indicator"]
    assert len(reports["labor.pdf"]["ai_indicator"]["windows"]) > 1
    assert reports["labor.mp4"]["ai_indicator"]["value"] is None
    for name in ("market.docx", "cures.docx"):
        assert reports[name]["peer_matched_words"] == reports[name]["external_matched_words"] == 0
    [memo] = [
        r for r in load(SAMPLES / "dataset_manifest.json")["submissions"] if r["role"] == "llm"
    ]
    assert reports[memo["id"]]["scores"]["ai_generated_probability"] is not None


def test_common_template(run):
    import pymupdf

    statement = load(SAMPLES / "dataset_manifest.json")["institutional_evidence"]
    for path in SAMPLES.glob("fomc-*.pdf"):
        with pymupdf.open(path) as pdf:
            assert statement in " ".join(pdf[0].get_text().split())
        r = run[3][path.name]
        assert "possible_template_or_revision_family" in r["warnings"]
        assert any("statutory mandate" in ex.get("passage", "") for ex in r["excluded"])
        assert not any(statement in " ".join(h["query_passage"].split()) for h in r["peer_matches"])


def test_external_and_citations(run):
    _, batch, _, reports = run
    for name, source in [
        ("labor.pdf", "labor-archive.txt"),
        ("labor.mp4", "labor-archive.txt"),
        ("middle.docx", "middle-archive.txt"),
        ("middle.mp4", "middle-archive.txt"),
    ]:
        assert any(
            h["matched_file"] == source and h["location"]["matched_line"] >= 1
            for h in reports[name]["external_matches"]
        )
    docs = {d.name: d for d in batch.submissions + batch.references}
    for name, r in reports.items():
        for h in r["peer_matches"] + r["multimodal_matches"] + r["external_matches"]:
            loc = h["location"]
            for prefix, doc in [("query", docs[name]), ("matched", docs[h["matched_file"]])]:
                start, end = loc[prefix + "_start_char"], loc[prefix + "_end_char"]
                assert any(
                    b.text[start:end] == h[prefix + "_passage"]
                    and all(loc[prefix + "_" + k] == v for k, v in b.location.items())
                    for b in scoring_blocks(doc.blocks)
                )


def test_unmodified_pdf_copied_under_new_name(tmp_path):
    for name in ["first.pdf", "second.pdf"]:
        shutil.copyfile(SAMPLES / "labor.pdf", tmp_path / name)
    kb = tmp_path / "kb"
    kb.mkdir()
    batch = build(tmp_path, kb, CFG)
    peers, _ = batch.predict(CFG)
    for d in batch.submissions:
        assert coverage(d, peers[d.name]) == 100
        assert all(h.source.doc != d.name for h in peers[d.name])


def test_long_windows_no_truncation_or_double_credit():
    record = next(
        r for r in load(SAMPLES / "dataset_manifest.json")["submissions"] if r["id"] == "labor.pdf"
    )
    text = re.sub(r"[.!?]", "", " ".join(record["passages"]))
    docs = [Document(n, blocks=[Block(text, {"page": 1})]) for n in ("left.pdf", "right.pdf")]
    model = encoder()
    chunks = prepare(docs, model.tokenizer, CFG)
    assert all(len(model.tokenizer.encode(c.text)) <= model.max_seq_length for c in chunks)
    assert len(chunks) > 4
    assert any(len(c.ids) > 1 for c in chunks)
    index = Corpus(model, chunks, [], CFG.batch_size)
    hits = index.search({d.name: d for d in docs}, CFG)
    assert coverage(docs[0], hits[docs[0].name]) == 100


def test_short_exact_and_repeated_sentence():
    docs = [
        Document(n, blocks=[Block("Hi everybody. Hi everybody.", {"paragraph": 1})])
        for n in ("a.docx", "b.docx")
    ]
    model = encoder()
    chunks = prepare(docs, model.tokenizer, CFG)
    assert len(chunks) == 2 and len(docs[0].atoms) == 1
    hits = Corpus(model, chunks, [], 4).search({d.name: d for d in docs}, CFG)
    assert coverage(docs[0], hits["a.docx"]) == 100


def test_repeat_reports_are_stable(run):
    root, batch, _, reports = run
    publish(batch, root, CFG)
    assert all(load(root / (name + ".json")) == r for name, r in reports.items())
