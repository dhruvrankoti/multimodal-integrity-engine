"""Trace published artifacts to the locked official source inventory."""

import hashlib
import json
import subprocess
from urllib.parse import urlparse

import docx
import pymupdf
import pytest

from src.models import ROOT

SAMPLES = ROOT / "sample_submissions"
MANIFEST = json.loads((SAMPLES / "dataset_manifest.json").read_text("utf8"))
RECORDS = {r["id"]: r for r in MANIFEST["submissions"]}


def test_source_locks():
    sources = json.loads((ROOT / "scripts/sources.json").read_text("utf8"))
    sources = {s["url"]: s["sha256"] for s in sources.values()}
    for name, r in RECORDS.items():
        if r["role"] in ("llm", "fault"):
            assert r["url"] is None and r["source_sha256"] is None
            if r["role"] == "llm":
                doc = docx.Document(SAMPLES / name)
                assert "Codex" in doc.core_properties.author
                assert [p.text for p in doc.paragraphs] == r["passages"]
            continue
        assert urlparse(r["url"]).hostname in {
            "obamawhitehouse.archives.gov",
            "www.federalreserve.gov",
        }
        assert sources[r["url"]] == r["source_sha256"]
        if r["url"].endswith(".pdf"):
            assert r["sha256"] == r["source_sha256"]
        if name.endswith(".docx"):
            paragraphs = [p.text for p in docx.Document(SAMPLES / name).paragraphs]
            assert paragraphs == r["passages"]
    for name, r in MANIFEST["references"].items():
        path = ROOT / "reference_data" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
        assert path.read_text("utf8").splitlines() == r["passages"]
        assert r["url"] in sources


def test_pdf_remarks_are_preserved():
    with pymupdf.open(SAMPLES / "labor.pdf") as pdf:
        observed = " ".join(" ".join(p.get_text() for p in pdf).split())
    expected = " ".join(RECORDS["labor.pdf"]["passages"])
    assert expected == observed


@pytest.mark.parametrize("video", ["labor.mp4", "middle.mp4"])
def test_actual_time_cut_and_script(video):
    row = RECORDS[video]
    start, end = row["clip_seconds"]
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type:format=duration",
                "-of",
                "json",
                str(SAMPLES / video),
            ]
        )
    )
    assert {s["codec_type"] for s in info["streams"]} == {"audio", "video"}
    assert abs(float(info["format"]["duration"]) - (end - start)) < 0.1
    other = next(iter(row["peer_sources"]))
    assert row["script_url"] == RECORDS[other]["url"]
    assert row["passages"][0] in " ".join(RECORDS[other]["passages"])


def test_reciprocal_manifest():
    pairs = {(a, b): kind for a, b, kind in MANIFEST["peer_pairs"]}
    assert len(pairs) == len(MANIFEST["peer_pairs"])
    for (a, b), kind in pairs.items():
        assert a != b and (b, a) not in pairs
        assert RECORDS[a]["peer_sources"][b] == RECORDS[b]["peer_sources"][a] == kind


def test_glue_denominators_and_symmetric_features():
    pytest.importorskip("pyarrow")
    from scripts.benchmark import confusion
    from scripts.meaning import features

    labels = [1 if r["peer_sources"] else 0 for r in RECORDS.values()]
    assert confusion(labels, [True] * len(labels))["fp"] == labels.count(0)
    assert confusion([0], [False])["recall"] is None
    left = RECORDS["parks.docx"]["passages"][0]
    right = RECORDS["parks-brief.docx"]["passages"][0]
    assert features(left, right, 0.9) == features(right, left, 0.9)


def test_reject_source_corruption(tmp_path):
    pytest.importorskip("bs4")
    from scripts.build_dataset import acquire

    filename = "labor.mp4"
    (tmp_path / filename).write_bytes((SAMPLES / filename).read_bytes()[:4096])
    with pytest.raises(ValueError, match="checksum"):
        acquire(tmp_path, filename)
