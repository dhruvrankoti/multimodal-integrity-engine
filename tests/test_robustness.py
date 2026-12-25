"""Additional boundary cases independent from the authored manifest."""

import json

import docx
import pytest

from scripts.evaluate import metrics, word_error
from src.config import settings
from src.engine import build
from src.matching import Corpus
from src.models import ROOT, encoder
from src.prepare import prepare
from src.report import publish
from src.types import Block, Document


def test_metric_denominators():
    r = metrics(set(range(5)), {1, 2}, {2, 3})
    assert (r["tp"], r["tn"], r["fp"], r["fn"]) == (1, 2, 1, 1)
    assert (r["precision"], r["recall"], r["f1"]) == (0.5, 0.5, 0.5)
    assert metrics({0}, {0}, set())["precision"] is None
    assert word_error("the economy changed", "the economy has changed")["edits"] == 1


@pytest.mark.integration
def test_unpunctuated_prefix_retains_answer():
    common = " ".join(
        (ROOT / "reference_data/labor-archive.txt").read_text(encoding="utf8").split()[:30]
    )
    docs = [
        Document(f"{n}.docx", [Block(common + f" solution{n} remains visible.", {"paragraph": 1})])
        for n in range(5)
    ]
    prepare(docs, encoder().tokenizer, settings())
    for n, doc in enumerate(docs):
        assert doc.atoms[0].original == f"solution{n} remains visible."
        assert doc.excluded[0]["words"] == 30


@pytest.mark.integration
def test_independent_indexes_and_many_identical_copies():
    cfg = settings()
    sentence = "Even before the recession, working Americans faced decades of slow wage growth."
    docs = [Document(f"{n}.pdf", [Block(sentence, {"page": 1})]) for n in range(5)]
    refs = [
        Document(
            "book.txt",
            [
                Block(
                    "Even before the recession, working Americans face decades of slow wage growth.",
                    {"line": 1},
                )
            ],
        )
    ]
    model = encoder()
    peers = prepare(docs, model.tokenizer, cfg)
    external = prepare(refs, model.tokenizer, cfg, peer=False)
    index = Corpus(model, peers, external, 4)
    names = {d.name: d for d in docs + refs}
    p = index.search(names, cfg)
    e = index.search(names, cfg, external=True)
    assert len(p) == 5 and all(len(rows) == 4 for rows in p.values())
    assert all(h.exact for rows in p.values() for h in rows)
    assert len(e) == 5 and all(
        not h.exact and h.source.doc == "book.txt" for rows in e.values() for h in rows
    )


@pytest.mark.integration
def test_damaged_mixed_batch_and_empty_kb(tmp_path):
    source = tmp_path / "in"
    kb = tmp_path / "refs"
    out = tmp_path / "out"
    source.mkdir()
    kb.mkdir()
    for ext in ("pdf", "mp4", "docx"):
        (source / f"damaged.{ext}").write_bytes(b"unreadable file content")
    (source / "unrelated.json").write_text("inert", encoding="utf8")
    doc = docx.Document()
    doc.add_paragraph("Have a great weekend.")
    doc.save(source / "fresh.DOCX")
    cfg = settings()
    summary = publish(build(source, kb, cfg), out, cfg)
    assert (summary["files"], summary["evaluated"]) == (4, 1)
    r = json.loads((out / "fresh.DOCX.json").read_text(encoding="utf8"))
    assert r["scores"]["external_similarity_percentage"] is None
    assert r["total_integrity_risk"] == "INSUFFICIENT"
    assert not r["peer_matches"]
