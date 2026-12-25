"""Writing classification is independent of names, peer frequency and class labels."""

import json
from itertools import chain

import pytest

from src.models import ROOT, classifier
from src.style import abstention, clean, indicator, windows
from src.types import Block, Document


@pytest.mark.parametrize("size", [1, 509, 510, 511, 1021, 5000])
def test_windows_preserve_every_token_once(size):
    tokens = list(range(size))
    chunks = list(windows(tokens))
    assert list(chain.from_iterable(chunks)) == tokens
    lengths = [len(c) for c in chunks]
    assert max(lengths) <= 510 and max(lengths) - min(lengths) <= 1


def test_abstain_on_unsuitable_inputs():
    assert abstention("Too short.")
    assert abstention("numbers " * 500)
    assert abstention(" ".join(str(i) for i in range(500)))
    assert abstention(" ".join("अध्ययन" + str(i) for i in range(200)))
    assert clean(" Ｂig\u200b \n test") == "Big test"


def sample():
    manifest = json.loads((ROOT / "sample_submissions/dataset_manifest.json").read_text("utf8"))
    return next(r["passages"] for r in manifest["submissions"] if r["role"] == "llm")


@pytest.mark.integration
def test_metadata_and_peer_filtering_cannot_change_score():
    raw = sample()
    a = Document("genuine.docx", blocks=[Block(s, {"paragraph": i}) for i, s in enumerate(raw)])
    b = Document("generated.pdf", blocks=[Block(" ".join(raw), {"page": 1})])
    a.excluded.append({"reason": "common_text"})
    result = indicator(a)
    assert result["value"] is not None and result == indicator(b)
    tokenizer, model, positive = classifier()
    assert model.config.id2label[positive] == "AI"
    # Compare the implementation with direct inference on the same short text.
    import torch

    tokens = tokenizer(clean(" ".join(raw)), return_tensors="pt")
    assert tokens.input_ids.shape[1] <= 512
    with torch.inference_mode():
        expected = model(**tokens).logits.softmax(-1)[0, positive].item()
    assert result["value"] == pytest.approx(expected * 100, abs=0.001)


def test_missing_classifier_is_explicit(monkeypatch, tmp_path):
    from src import models

    monkeypatch.setattr(models, "CACHE", tmp_path)
    classifier.cache_clear()
    doc = Document("case.pdf", blocks=[Block(" ".join(sample()), {"page": 1})])
    result = indicator(doc)
    assert result["value"] is None and result["error"].startswith("authorship_unavailable")
    assert "src.models" in result["reason"]


def test_cutoff_only_uses_validation_negatives():
    pytest.importorskip("pyarrow")
    from scripts.classifier import choose

    negatives = [{"label": 0, "score": n} for n in range(100)]
    assert choose(negatives) == 98
    assert choose(negatives + [{"label": 1, "score": 0}]) == 98
    with pytest.raises(ValueError):
        choose([])


@pytest.mark.integration
@pytest.mark.parametrize("second", [False, True])
def test_token_boundaries_and_direct_inference(second):
    """Both fast tokenizers must match their native special-token processing."""
    import torch

    from src.models import verifier
    from src.style import predict

    text = clean(" ".join(sample()))
    tokenizer, model, index = verifier() if second else classifier()
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
    [(size, score)] = predict(text, second=second)
    assert size + 2 == ids.shape[1]
    assert score == pytest.approx(logits.softmax(-1)[0, index].item(), abs=1e-6)


@pytest.mark.integration
def test_short_text_boundaries_and_confirmation():
    from dataclasses import replace

    from src.config import settings
    from src.prepare import WORDS
    from src.style import score_text

    text = clean(" ".join(sample()))
    words = list(WORDS.finditer(text))

    def prefix(n):
        return text[: words[n].start()]

    assert score_text(prefix(59))["value"] is None
    cfg = settings()
    for length in (60, 99, 100, 133, 199, 200):
        raw = text + " " + text
        raw = raw[: list(WORDS.finditer(raw))[length].start()]
        result = score_text(raw, cfg)
        assert result["words"] == length
        if not result["review"]:
            assert result["decision"] == ("inconclusive" if length < 200 else "below cutoff")

    # Exercise both outcomes at the actual model scores without mocking either model.
    enabled = replace(cfg, short_primary=0, short_confirm=0)
    actual = score_text(prefix(80), enabled)
    assert actual["review"] and actual["decision"] == "review"
    floor = actual["confirmation"]["value"]
    assert 0 < floor < 100
    boundary = replace(cfg, short_primary=actual["value"], short_confirm=floor)
    assert score_text(prefix(80), boundary)["review"]
    assert not score_text(prefix(80), replace(boundary, short_confirm=floor + 0.001))["review"]
    assert not score_text(prefix(80), replace(boundary, short_primary=actual["value"] + 0.001))[
        "review"
    ]
    medium = replace(cfg, medium_primary=0, medium_confirm=0)
    assert score_text(text, medium)["review"]
    assert "confirmation" not in score_text(text + " " + text, medium)
    standard = score_text(text, replace(cfg, ai_review=0))
    assert standard["review"] and "confirmation" not in standard


@pytest.mark.integration
def test_cannot_review_if_required_verifier_missing(monkeypatch, tmp_path):
    from dataclasses import replace

    from src import models
    from src.config import settings

    doc = Document("example.pdf", blocks=[Block(" ".join(sample()), {"page": 1})])
    classifier()
    models.verifier.cache_clear()
    monkeypatch.setattr(models, "CACHE", tmp_path)
    result = indicator(doc, replace(settings(), medium_primary=0))
    assert result["review"] is None and result["decision"] == "abstained"
    assert "error" in result


def test_locked_thresholds_and_false_alerts():
    from src.config import settings

    cfg = settings()
    data = json.loads((ROOT / "docs/business.json").read_text("utf8"))
    for band, gates in [
        ("60-99", [cfg.short_primary, cfg.short_confirm]),
        ("100-199", [cfg.medium_primary, cfg.medium_confirm]),
    ]:
        experiment = data["revised_short"] if band == "60-99" else data[band]
        assert experiment["thresholds"] == gates
        groups = experiment["groups"]
        assert all(row["extra_fp"] == 0 for row in groups.values())
        assert groups["business"]["extra_tp"] + groups["finance"]["extra_tp"] > 0
        if band == "60-99":
            assert groups["new_business"]["extra_tp"] > 0
            assert not any(x["final_fp"] for x in experiment["mail"].values())
        for name in ["complete_finance", "email"]:
            assert data[name][band]["final_fp"] <= data[name][band]["baseline_fp"]


def test_joint_development_rule_preserves_old_decisions():
    pytest.importorskip("pyarrow")
    from scripts.business import compare, fit

    # A previously flagged human is still counted. A newly caught case needs both scores.
    rows = [
        ((99.91, 97), (99.99, 65)),
        ((99.7, 88), (99.72, 93)),
        ((90, 97), (95, 80)),
        ((None, None), (5, None)),
    ]
    gates = fit(rows, short=False)
    counts = compare(rows, False, gates)
    assert counts["baseline_fp"] == counts["baseline_tp"] == 1
    assert counts["extra_fp"] == 0 and counts["extra_tp"] == 1
    assert counts["skipped_human"] == 1
