import subprocess
import sys
from dataclasses import replace

import docx
import pytest
from reportlab.pdfgen.canvas import Canvas

from src import models
from src.config import settings
from src.ingest import read
from src.matching import Hit, coverage
from src.prepare import normalize
from src.report import assess, clock, escape, passage
from src.style import indicator
from src.types import Atom, Block, Chunk, Document


def test_normalize_and_clock():
    assert normalize("Ｆresh \t tea\u00ad\u200b\nIN  café") == "fresh tea in café"
    assert clock(3599.9998) == "01:00:00.000"
    assert clock(61.014) == "00:01:01.014"
    assert "<" not in escape("<img>")


def test_coverage_is_union_not_mean_or_sum():
    doc = Document("review.pdf")
    for n in (2, 3, 5, 10):
        t = "word " * n
        doc.atoms.append(Atom(Block(t, {}), 0, len(t), t, n))

    def hit(ids, source):
        return Hit(Chunk(doc.name, ids, ""), Chunk(source, (0,), ""), 0.82, False, ids)

    a, b = hit((0, 1), "x"), hit((1, 2), "y")
    assert coverage(doc, [a, a]) == 25
    assert coverage(doc, [b, a, a]) == 50
    assert coverage(doc, [a, b, hit((3,), "z")]) == 100
    assert coverage(doc, []) == 0
    assert coverage(Document("empty.pdf"), []) is None


def test_writing_signal_is_independent_of_risk():
    d = Document("formal.docx")
    assert indicator(d)["value"] is None
    text = " ".join(["Formal writing can be difficult to evaluate from a single example."] * 10)
    d.atoms.append(Atom(Block(text, {}), 0, len(text), normalize(text), len(text.split())))
    assert assess(d, 0, 0, True, settings())[0] == "LOW"
    assert "review cutoff" in assess(d, 0, 0, True, settings())[1]


@pytest.mark.parametrize("suffix", ["pdf", "docx", "mp4"])
def test_corruption_isolated(tmp_path, suffix):
    path = tmp_path / ("broken." + suffix)
    path.write_bytes(b"damaged submission")
    result = read(path)
    assert result.status == "skipped" and result.warnings and not result.blocks
    path.write_bytes(b"")
    assert read(path).warnings == ["empty_file"]


def test_image_only_pdf(tmp_path):
    path = tmp_path / "bare.pdf"
    canvas = Canvas(str(path))
    canvas.rect(50, 50, 30, 100)
    canvas.save()
    assert "no_extractable_text" in read(path).warnings


def test_docx_sections_blank_paragraphs_and_cells(tmp_path):
    src = docx.Document()
    src.add_paragraph("first")
    src.add_paragraph()
    src.add_section()
    src.add_paragraph("second")
    table = src.add_table(1, 2)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "only once"
    path = tmp_path / "regions.DOCX"
    src.save(path)
    d = read(path)
    assert [b.text for b in d.blocks] == ["first", "second", "only once"]
    assert d.blocks[1].location == {"section": 2, "paragraph": 4}
    assert d.blocks[2].location["row"] == 1
    assert all("page" not in b.location for b in d.blocks)


def test_missing_track(tmp_path):
    path = tmp_path / "video only.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(models.ROOT / "sample_submissions/labor.mp4"),
            "-c:v",
            "copy",
            "-t",
            "1",
            "-an",
            str(path),
        ],
        check=True,
    )
    assert read(path).warnings == ["no_audio_stream"]


def test_missing_tools(monkeypatch):
    monkeypatch.setenv("PATH", "")
    r = read(models.ROOT / "sample_submissions/labor.mp4")
    assert r.status == "error" and r.warnings == ["missing_ffprobe"]


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "CACHE", tmp_path)
    with pytest.raises(RuntimeError, match="python -m src.models"):
        models.require("encoder")


def test_dependency_error_cli(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "run_integrity_check.py",
            "--input_dir",
            "sample_submissions",
            "--output_dir",
            str(tmp_path),
        ],
        cwd=models.ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "requirements.txt" in result.stderr


def test_invalid_settings():
    with pytest.raises(ValueError):
        replace(settings(), threshold=1.1)
    with pytest.raises(ValueError):
        replace(settings(), max_tokens=300)


def test_unicode_evidence_offsets():
    text = "  Full Ａ    and  café.  "
    d = Document("notes.pdf")
    d.atoms = [Atom(Block(text, {"page": 7}), 2, len(text) - 2, normalize(text), 4)]
    quote, where = passage(d, Chunk(d.name, (0,), normalize(text)), "query")
    assert quote == "Full Ａ    and  café."
    assert where["query_page"] == 7 and where["query_start_char"] == 2
