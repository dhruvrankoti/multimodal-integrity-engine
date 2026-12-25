"""Regression cases separate from the 15-file corpus. Use real models and media."""

import json
import random
import subprocess
from dataclasses import replace

import docx
import numpy as np
import pytest
from reportlab.pdfgen.canvas import Canvas

from src.config import settings
from src.engine import build
from src.ingest import read
from src.matching import Corpus, Hit, coverage
from src.models import ROOT, encoder
from src.prepare import WORDS as WORD_PATTERN
from src.prepare import prepare
from src.report import publish
from src.types import Atom, Block, Chunk, Document

CFG = settings()
SAMPLES = ROOT / "sample_submissions"
records = {
    r["id"]: r
    for r in json.loads((SAMPLES / "dataset_manifest.json").read_text("utf8"))["submissions"]
}
WORDS = records["labor.mp4"]["passages"][0].split()
QUOTE = " ".join(WORDS[7:20])
EXTRA = " ".join(records["cures.docx"]["passages"][2].split()[:8])
OTHERS = [records[n]["passages"][1] for n in ("market.docx", "middle.docx", "parks.docx")]
LINE = " ".join(WORDS[7:27])


def word(path, *paragraphs):
    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    document.save(path)


def audit(folder, name="query.docx", reference=None):
    kb = folder / "refs"
    kb.mkdir(exist_ok=True)
    if reference:
        (kb / "source.txt").write_text(reference, encoding="utf8")
    batch = build(folder, kb, CFG)
    publish(batch, folder / "reports", CFG)
    return json.loads((folder / "reports" / (name + ".json")).read_text(encoding="utf8"))


@pytest.mark.integration
def test_reference_score_is_invariant_to_peers(tmp_path):
    word(tmp_path / "query.docx", EXTRA, QUOTE)
    solo = audit(tmp_path, reference=QUOTE)
    for i, other in enumerate(OTHERS):
        word(tmp_path / f"other{i}.docx", other, QUOTE)
    batch = audit(tmp_path, reference=QUOTE)
    assert solo["scores"]["external_similarity_percentage"] == round(1300 / 21, 2)
    assert (
        batch["scores"]["external_similarity_percentage"]
        == solo["scores"]["external_similarity_percentage"]
    )
    assert batch["external_matches"] == solo["external_matches"]
    assert batch["total_integrity_risk"] == solo["total_integrity_risk"] == "HIGH"
    assert batch["external_eligible_words"] == 21 and batch["eligible_words"] == 8


@pytest.mark.integration
@pytest.mark.parametrize(
    "line",
    [LINE, " ".join(WORDS[:38])],
)
def test_embedded_copy_exact_fraction(tmp_path, line):
    word(tmp_path / "query.docx", line)
    word(tmp_path / "source.docx", QUOTE)
    r = audit(tmp_path)
    assert r["scores"]["peer_similarity_percentage"] == round(1300 / len(line.split()), 2)
    assert r["peer_matched_words"] == 13
    h = r["peer_matches"][0]
    assert h["method"] == "verbatim words" and h["query_passage"] == h["matched_passage"] == QUOTE
    assert h["location"]["query_start_char"] == line.index(QUOTE)


@pytest.mark.integration
def test_multi_source_span_union(tmp_path):
    text = LINE
    word(tmp_path / "query.docx", text)
    word(tmp_path / "a.docx", QUOTE)
    word(tmp_path / "b.docx", " ".join(text.split()[7:17]))
    result = audit(tmp_path)
    assert result["peer_matched_words"] == 17
    assert result["scores"]["peer_similarity_percentage"] == 85
    assert {h["matched_file"] for h in result["peer_matches"]} == {"a.docx", "b.docx"}


def test_word_union_against_bitmap():
    rng = random.Random(3811)
    d = Document("q.pdf")
    for n in (21, 12, 19):
        raw = "word " * n
        d.atoms.append(Atom(Block(raw, {}), 0, len(raw), raw, n))
    for _ in range(200):
        hits = []
        mask = [False] * 52
        for j in range(rng.randrange(25)):
            i = rng.randrange(3)
            start, end = sorted(rng.sample(range(d.atoms[i].words + 1), 2))
            whole = rng.random() < 0.1
            if whole:
                start, end = 0, d.atoms[i].words
            span = None if whole else (start, end, 0, end - start)
            hits.append(
                Hit(Chunk(d.name, (i,), "x"), Chunk(str(j), (0,), "y"), 1, True, (i,), span)
            )
            for k in range(start, end):
                mask[[0, 21, 33][i] + k] = True
        assert coverage(d, hits) == round(100 * sum(mask) / 52, 2)


@pytest.mark.integration
def test_vector_retrieval_vs_independent_dot_products():
    docs = [
        Document(str(i) + ".pdf", [Block(t, {"page": 1})])
        for i, t in enumerate(
            [
                QUOTE,
                LINE,
                EXTRA,
                OTHERS[0].split(". ")[0],
                QUOTE,
            ]
        )
    ]
    model = encoder()
    peers = prepare(docs, model.tokenizer, CFG)
    corpus = Corpus(model, peers, [], batch=2)
    matrix = corpus.matrix(peers).astype("float64")
    matrix /= np.linalg.norm(matrix, axis=1)[:, None]
    expected = matrix @ matrix.T
    for cutoff in (0.05, 0.50, 0.75, 0.95, 1):
        found = {
            (q, s): v
            for q, s, v, _ in corpus.candidates(replace(CFG, batch_size=2, threshold=cutoff))
        }
        assert set(found) == {
            (q, s)
            for i, q in enumerate(peers)
            for j, s in enumerate(peers)
            if q.doc != s.doc and (q.text == s.text or expected[i, j] >= cutoff)
        }
        assert all(
            abs(v - expected[peers.index(q), peers.index(s)]) < 2e-6 for (q, s), v in found.items()
        )


@pytest.mark.integration
def test_renamed_delayed_video_and_new_page(tmp_path):
    # Remux existing audio with a real nonzero presentation start. No manifest is copied.
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(SAMPLES / "labor.mp4"),
            "-itsoffset",
            "3",
            "-i",
            str(SAMPLES / "middle.mp4"),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            str(tmp_path / "take.MP4"),
        ],
        check=True,
    )
    canvas = Canvas(str(tmp_path / "new.pdf"))
    for text in [QUOTE, EXTRA, "Between 1980 and 2007, real wages barely grew each year."]:
        canvas.drawString(20, 400, text)
        canvas.showPage()
    canvas.save()
    result = audit(tmp_path, "take.MP4")
    match = next(m for m in result["multimodal_matches"] if "1980" in m["query_passage"])
    loc = match["location"]
    assert loc["matched_page"] == 3 and 6.8 <= loc["query_start_seconds"] <= 8.8
    assert 12 <= loc["query_end_seconds"] <= 14.5 and loc["query_audio_track"] == 1


def muted_copy(path, second=False):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(SAMPLES / "middle.mp4"),
        "-map",
        "0:v",
        "-map",
        "0:a",
    ]
    if second:
        command += ["-map", "0:a"]
    subprocess.run(
        command + ["-c:v", "copy", "-filter:a:0", "volume=0", "-c:a", "aac", str(path)], check=True
    )


@pytest.mark.integration
def test_silent_first_stream(tmp_path):
    path = tmp_path / "two.mp4"
    muted_copy(path, True)
    d = read(path)
    assert d.status == "ok" and d.blocks[0].location["audio_track"] == 2
    assert "1980" in " ".join(b.text for b in d.blocks)


@pytest.mark.integration
def test_empty_and_muted_only_as_fault_injection(tmp_path):
    (tmp_path / "blank.pdf").touch()
    muted_copy(tmp_path / "muted.mp4")
    word(tmp_path / "query.docx", QUOTE)
    assert audit(tmp_path)["status"] == "ok"
    for name, reason in [("blank.pdf", "empty_file"), ("muted.mp4", "silent_audio")]:
        r = json.loads((tmp_path / "reports" / (name + ".json")).read_text("utf8"))
        assert r["status"] == "skipped" and reason in r["warnings"]
        assert all(v is None for v in r["scores"].values())


def test_nested_cells_and_varying_margin_figures(tmp_path):
    document = docx.Document()
    inner = document.add_table(1, 1).cell(0, 0).add_table(1, 1)
    inner.cell(0, 0).text = QUOTE
    document.save(tmp_path / "nested.docx")
    result = read(tmp_path / "nested.docx")
    assert result.blocks[0].text == QUOTE
    assert result.blocks[0].location["parent_cells"] == [[1, 1, 1]]
    path = tmp_path / "numbers.pdf"
    canvas = Canvas(str(path))
    for i in (10, 30, 70):
        canvas.drawString(42, 800, f"The audited target was {i} units.")
        canvas.drawString(42, 600, "Details below.")
        canvas.showPage()
    canvas.save()
    assert sum("audited" in b.text for b in read(path).blocks) == 3


@pytest.mark.integration
def test_numeric_difference_and_negation_are_visible(tmp_path):
    # A controlled edit to an authentic quote tests caution flags, not benchmark data.
    original = records["middle.mp4"]["passages"][0].split(". ")[1] + "."
    word(tmp_path / "query.docx", original)
    word(tmp_path / "other.docx", original.replace("1980", "1990").replace("barely", "never"))
    match = audit(tmp_path)["peer_matches"][0]
    assert len(match["review_notes"]) == 2


@pytest.mark.integration
def test_shared_title_and_shared_body_are_distinguished(tmp_path):
    for i, text in enumerate((EXTRA, OTHERS[1])):
        word(tmp_path / f"case{i}.docx", "Federal Open Market Committee", text)
    assert audit(tmp_path, "case0.docx")["peer_matched_words"] == 0
    for i in range(5):
        word(tmp_path / f"case{i}.docx", f"Author{i}", QUOTE, EXTRA)
    r = audit(tmp_path, "case0.docx")
    assert "shared_body_requires_review" in r["warnings"]
    assert r["peer_matched_words"] == 21


@pytest.mark.integration
def test_brief_answers_after_a_shared_prompt(tmp_path):
    for i in range(5):
        word(tmp_path / f"answer{i}.docx", QUOTE, f"Answer{i}")
    r = audit(tmp_path, "answer0.docx")
    assert r["eligible_words"] == 1 and r["peer_matched_words"] == 0
    assert r["total_integrity_risk"] == "INSUFFICIENT"


@pytest.mark.parametrize("change", [{"batch_size": 2.5}, {"threshold": True}, {"max_tokens": 32.1}])
def test_non_integral_configuration(change):
    with pytest.raises(ValueError):
        replace(CFG, **change)


@pytest.mark.integration
def test_five_answers_with_a_common_150_word_prompt(tmp_path):
    brief = records["parks-brief.docx"]["passages"][0]
    prompt = brief[: list(WORD_PATTERN.finditer(brief))[149].end()] + "."
    for i, name in enumerate(
        ["parks.docx", "middle.docx", "market.docx", "labor.pdf", "cures.docx"]
    ):
        word(tmp_path / f"case{i}.docx", prompt, records[name]["passages"][3])
    audit(tmp_path, "case0.docx")
    for path in tmp_path.glob("case*.docx"):
        row = json.loads((tmp_path / "reports" / (path.name + ".json")).read_text("utf8"))
        assert sum(e["words"] for e in row["excluded"] if e["reason"] == "common_text") == 150
        assert row["peer_matched_words"] == 0
        assert row["eligible_words"] > 0
