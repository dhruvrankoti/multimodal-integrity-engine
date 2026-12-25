"""Find embedded copies that sentence vectors dilute. All ranges use local word positions."""

from collections import defaultdict
from difflib import SequenceMatcher

from .prepare import WORDS, normalize
from .types import Atom, Chunk, Document

MIN_RUN = 8


def word_spans(atom: Atom):
    return list(WORDS.finditer(atom.original))


def excerpt(atom: Atom, start: int, stop: int):
    words = word_spans(atom)
    return atom.start + words[start].start(), atom.start + words[stop - 1].end()


def sequences(chunks, docs):
    for window in chunks:
        if len(window.ids) != 1:
            continue
        atom = docs[window.doc].atoms[window.ids[0]]
        words = tuple(normalize(m.group()) for m in word_spans(atom))
        # Skip rare NFKC expansions that change the number of words.
        if len(words) >= MIN_RUN and len(words) == atom.words:
            yield window, words


def shingles(words):
    return {words[i : i + MIN_RUN] for i in range(len(words) - MIN_RUN + 1)}


def embedded(queries: list[Chunk], targets: list[Chunk], docs: dict[str, Document]):
    """Only compare sentences sharing an eight-word key. Avoid all-pairs string alignment."""
    index = defaultdict(list)
    contents = {}
    for source, tokens in sequences(targets, docs):
        contents[source] = tokens
        for key in shingles(tokens):
            index[key].append(source)
    for query, words in sequences(queries, docs):
        candidates = {
            s for key in shingles(words) for s in index.get(key, ()) if s.doc != query.doc
        }
        for source in candidates:
            other = contents[source]
            if query.text == source.text:
                continue
            matches = SequenceMatcher(None, words, other, autojunk=False).get_matching_blocks()
            for start, offset, size in matches:
                if size < MIN_RUN:
                    continue
                # Preserve semantic assessment for near copies with small edits.
                # Containment, or extra context on both sides, needs span credit.
                if (
                    size != min(len(words), len(other))
                    and max(len(words), len(other)) - size < MIN_RUN
                ):
                    continue
                yield query, source, (start, start + size, offset, offset + size)
