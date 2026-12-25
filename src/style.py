"""An English writing signal. No access to source labels, filenames or other texts."""

import math
import re
import unicodedata

from .config import Settings, settings
from .models import MODELS, classifier, verifier
from .prepare import WORDS
from .types import Document

MIN_WORDS = 60
WINDOW = 510  # two additional positions for the two boundary tokens


def clean(raw: str) -> str:
    text = unicodedata.normalize("NFKC", raw)
    return " ".join(re.sub("[\u00ad\u200b\ufeff]", "", text).split())


def abstention(text: str, minimum: int = MIN_WORDS) -> str | None:
    words = WORDS.findall(text)
    if len(words) < minimum:
        return f"Needs at least {minimum} words."
    if len(set(w.casefold() for w in words)) < 25:
        return "Too little distinct vocabulary."
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 2 * len(words) or sum(c.isascii() for c in letters) < 0.85 * len(letters):
        return "Insufficient English prose for this classifier."
    return None


def windows(ids: list[int]):
    """Partition token positions exactly once, without a very short last window."""
    count = math.ceil(len(ids) / WINDOW)
    for i in range(count):
        yield ids[i * len(ids) // count : (i + 1) * len(ids) // count]


def predict(text: str, *, second=False) -> list[tuple[int, float]]:
    """Return each window's content length and positive-class softmax score."""
    import torch

    tokenizer, model, positive = verifier() if second else classifier()
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
    parts = list(windows(ids))
    result = []
    with torch.inference_mode():
        for i in range(0, len(parts), 4):
            batch = parts[i : i + 4]
            # The generic fast tokenizer does not implement build_inputs_with_special_tokens.
            rows = [
                torch.tensor([tokenizer.cls_token_id, *p, tokenizer.sep_token_id]) for p in batch
            ]
            ids_batch = torch.nn.utils.rnn.pad_sequence(
                rows, batch_first=True, padding_value=tokenizer.pad_token_id
            ).to(model.device)
            positions = torch.arange(ids_batch.size(1), device=model.device)
            lengths = torch.tensor([len(r) for r in rows], device=model.device)
            mask = (positions[None, :] < lengths[:, None]).long()
            scores = (
                model(input_ids=ids_batch, attention_mask=mask)
                .logits.softmax(-1)[:, positive]
                .tolist()
            )
            if not all(math.isfinite(v) for v in scores):
                raise ValueError("Invalid classifier output")
            result.extend((len(p), v) for p, v in zip(batch, scores, strict=True))
    return result


def weighted(parts: list[tuple[int, float]]) -> float:
    return round(100 * sum(n * score for n, score in parts) / sum(n for n, _ in parts), 3)


def corroborated(primary, confirmation, gates):
    return (
        gates is not None
        and confirmation is not None
        and primary >= gates[0]
        and confirmation >= gates[1]
    )


def score_text(raw: str, cfg: Settings | None = None) -> dict:
    cfg = cfg or settings()
    text = clean(raw)
    reason = abstention(text)
    if reason:
        return {
            "value": None,
            "reason": reason,
            "cutoff": cfg.ai_review,
            "review": None,
            "decision": "abstained",
        }
    parts = predict(text)
    value = weighted(parts)
    count = len(WORDS.findall(text))
    review = count >= 100 and value >= cfg.ai_review
    rule = f"Review at {cfg.ai_review:g}"
    evidence = {"cutoff": cfg.ai_review}
    if count < 200 and not review:
        if count < 100:
            first, second = cfg.short_primary, cfg.short_confirm
            evidence["cutoff"] = first
            rule = "Review requires "
        else:
            first, second = cfg.medium_primary, cfg.medium_confirm
            rule += " or "
        rule += f"RoBERTa ≥ {first:g} and ModernBERT ≥ {second:g}"
        if value >= first:
            check = weighted(predict(text, second=True))
            evidence["confirmation"] = {
                "model": MODELS["verifier"][0],
                "revision": MODELS["verifier"][1],
                "value": check,
                "cutoff": second,
            }
            rule += f" (scored {check:.3f})"
            review = corroborated(value, check, (first, second))
    decision = "review" if review else ("inconclusive" if count < 200 else "below cutoff")
    explanation = "Uncalibrated writing score. Formal or edited prose may mislead the model."
    if count < 200:
        explanation = "Short text. This score is uncalibrated. A low score cannot establish human authorship. Check drafts if authorship matters."
    return {
        "value": value,
        "model": MODELS["authorship"][0],
        "revision": MODELS["authorship"][1],
        "words": count,
        "tokens": sum(n for n, _ in parts),
        "windows": [{"tokens": n, "score": round(100 * v, 3)} for n, v in parts],
        "review": review,
        "decision": decision,
        "rule": rule,
        "reason": explanation,
        **evidence,
    }


def indicator(doc: Document, cfg: Settings | None = None) -> dict:
    cfg = cfg or settings()
    result = {"value": None, "cutoff": cfg.ai_review, "decision": "abstained", "review": None}
    if doc.status != "ok":
        return {**result, "reason": "File unavailable."}
    if doc.kind == ".mp4":
        return {**result, "reason": "Speech transcripts are outside the classifier's scope."}
    # Preserve case and punctuation independently of peer template filtering.
    try:
        return score_text(" ".join(block.text for block in doc.blocks), cfg)
    except (ImportError, OSError, RuntimeError, ValueError, OverflowError) as exc:
        return {
            **result,
            "error": f"authorship_unavailable_{type(exc).__name__}",
            "reason": "Classifier unavailable. Check the input and run python -m src.models.",
        }
