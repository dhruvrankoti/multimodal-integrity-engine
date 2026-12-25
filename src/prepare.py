"""Preserve raw spans while creating sentence and overlapping context views."""

import logging
import re
import unicodedata
from collections import defaultdict

from .config import Settings
from .types import Atom, Block, Chunk, Document

BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n\s*\n+")
WORDS = re.compile(r"\w+(?:['’-]\w+)*", re.UNICODE)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u00ad\u200b\ufeff]", "", text)
    return " ".join(text.casefold().split())


def count(text: str) -> int:
    return len(WORDS.findall(text))


def sentences(block: Block, tokenizer, limit: int):
    """Split at sentence boundaries, then use fast tokenizer offsets for long runs."""
    start = 0
    for end in [m.start() for m in BOUNDARY.finditer(block.text)] + [len(block.text)]:
        while start < end and block.text[start].isspace():
            start += 1
        stop = start + len(block.text[start:end].rstrip())
        raw = block.text[start:stop]
        offsets = tokenizer(
            raw, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        # Prefer whole words over splitting a tokenized compound into fragments.
        cuts = []
        if len(offsets) > limit:
            for pos in range(limit // 2, len(offsets), limit // 2):
                cut = offsets[pos][0]
                floor = offsets[pos - limit // 2][0]
                while cut > floor and not raw[cut - 1].isspace():
                    cut -= 1
                if cut > floor and (not cuts or cut > cuts[-1]):
                    cuts.append(cut)
        left = start
        for right in [start + i for i in cuts] + [stop]:
            yield from bounded(block, left, right, tokenizer, limit)
            left = right
        start = end


def bounded(block, start, stop, tokenizer, limit):
    """Validate normalized tokens too. Compatibility characters can expand under NFKC."""
    raw = block.text[start:stop]
    start += len(raw) - len(raw.lstrip())
    stop = start + len(raw.strip())
    clean = normalize(block.text[start:stop])
    words = count(clean)
    if not words:
        return
    if len(tokenizer.encode(clean, add_special_tokens=False, verbose=False)) <= limit:
        yield Atom(block, start, stop, clean, words)
        return
    if stop - start <= 1:
        raise ValueError("indivisible_token_span")
    mid = (start + stop) // 2
    yield from bounded(block, start, mid, tokenizer, limit)
    yield from bounded(block, mid, stop, tokenizer, limit)


def prefix_keys(atom):
    """Word runs allow a prompt to run into the first answer without punctuation."""
    words = list(WORDS.finditer(atom.original))
    keys = [normalize(w.group()) for w in words]
    for i in range(len(words) - 11):
        yield tuple(keys[i : i + 12]), words[i + 11].end()


def split_prefix(atom, runs, minimum):
    end = 0
    for key, pos in prefix_keys(atom):
        if len(runs[key]) < minimum:
            break
        end = pos
    if not end:
        return None, atom
    rest = WORDS.search(atom.original, end)
    if not rest:
        return atom, None
    split = atom.start + rest.start()

    def part(a, b):
        original = atom.block.text[a:b].rstrip()
        clean = normalize(original)
        return Atom(atom.block, a, a + len(original), clean, count(clean))

    return part(atom.start, split), part(split, atom.end)


def exclude(doc, a, reason):
    doc.excluded.append(
        {
            "reason": reason,
            "words": a.words,
            "passage": a.original,
            **a.block.location,
            "start_char": a.start,
            "end_char": a.end,
        }
    )


def scoring_blocks(blocks):
    """Join short contiguous ASR fragments for retrieval only. Retain the raw transcript."""
    current = None
    for following in blocks:
        loc = following.location
        if (
            current
            and "segment" in current.location
            and "segment" in loc
            and loc["audio_track"] == current.location["audio_track"]
            and 0 <= loc["start_seconds"] - current.location["end_seconds"] <= 1
            and loc["end_seconds"] - current.location["start_seconds"] <= 20
            and not current.text.rstrip().endswith((".", "!", "?"))
        ):
            where = dict(
                current.location, segment_end=loc["segment"], end_seconds=loc["end_seconds"]
            )
            current = Block(current.text + " " + following.text, where)
        else:
            if current:
                yield current
            current = following
    if current:
        yield current


def prepare(docs: list[Document], tokenizer, cfg: Settings, *, peer=True) -> list[Chunk]:
    """Document frequency uses distinct normalized bodies. Repeated copies get one vote."""
    frequency = defaultdict(set)
    margins = defaultdict(set)
    runs = defaultdict(set)
    bodies = {}
    for doc in docs:
        if doc.status != "ok":
            continue
        try:
            doc.atoms = [
                a
                for b in scoring_blocks(doc.blocks)
                for a in sentences(b, tokenizer, cfg.max_tokens)
            ]
        except Exception as exc:
            doc.status = "error"
            doc.warnings.append(f"tokenization_failed_{type(exc).__name__}")
            logging.exception("Tokenization failed for %r", doc.name)
            continue
        if peer:
            body = tuple(a.clean for a in doc.atoms)
            signature = bodies.setdefault(body, len(bodies))
            for a in doc.atoms:
                frequency[a.clean].add(signature)
                if a.words >= 12:
                    for key, _ in prefix_keys(a):
                        runs[key].add(signature)
                if a.block.margin and a.words <= 16:
                    margins[a.block.margin, a.clean].add(signature)
    chunks = []
    for doc in docs:
        if doc.status != "ok":
            continue
        kept = []
        seen = set()
        for a in doc.atoms:
            common = len(frequency[a.clean]) >= cfg.common_documents
            if peer and not common and a.words >= 12:
                prefix, a = split_prefix(a, runs, cfg.common_documents)
                if prefix:
                    exclude(doc, prefix, "common_text")
                if a is None:
                    continue
            edge = (
                a.block.margin
                and len(margins[a.block.margin, a.clean]) >= 2
                and any(not b.margin for b in doc.blocks)
            )
            if common or edge or a.clean in seen:
                reason = "shared_margin" if edge else ("common_text" if common else "repeated_text")
                exclude(doc, a, reason)
            else:
                kept.append(a)
                seen.add(a.clean)
        # Avoid treating a shared body with only distinct titles as a benign prompt.
        # This is deliberately cautious when the surviving answer is very short.
        if (
            peer
            and (
                not kept
                or (
                    sum(a.words for a in kept) < cfg.min_semantic_words
                    and len(frequency[doc.atoms[-1].clean]) >= cfg.common_documents
                )
            )
            and any(x["reason"] == "common_text" for x in doc.excluded)
        ):
            doc.warnings.append("shared_body_requires_review")
            doc.excluded = [
                x
                for x in doc.excluded
                if x["reason"] not in ("common_text", "repeated_text", "shared_margin")
            ]
            kept = []
            seen.clear()
            for a in doc.atoms:
                if a.clean in seen:
                    exclude(doc, a, "repeated_text")
                else:
                    kept.append(a)
                    seen.add(a.clean)
        doc.atoms = kept
        if not kept:
            doc.status = "skipped"
            doc.warnings.append("no_distinct_text")
            continue
        for i, atom in enumerate(kept):
            chunks.append(Chunk(doc.name, (i,), atom.clean))
            # Add one right-looking window per sentence, never across a removed span.
            end = i + 1
            while end < min(i + 3, len(kept)):
                other = kept[end]
                if (
                    other.block is not atom.block
                    or atom.block.text[kept[end - 1].end : other.start].strip()
                ):
                    break
                text = normalize(atom.block.text[atom.start : other.end])
                if (
                    len(tokenizer.encode(text, add_special_tokens=False, verbose=False))
                    > cfg.max_tokens
                ):
                    break
                end += 1
            if end > i + 1:
                last = kept[end - 1]
                chunks.append(
                    Chunk(
                        doc.name,
                        tuple(range(i, end)),
                        normalize(atom.block.text[atom.start : last.end]),
                    )
                )
    return chunks
