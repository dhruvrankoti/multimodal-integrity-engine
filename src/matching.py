"""Exhaustive CPU range search and directional, word-weighted coverage."""

from collections import defaultdict
from dataclasses import dataclass

import faiss
import numpy as np

from .config import Settings
from .types import Chunk, Document
from .verbatim import embedded


@dataclass(frozen=True)
class Hit:
    query: Chunk
    source: Chunk
    cosine: float
    exact: bool
    supported: tuple[int, ...]
    clip: tuple[int, int, int, int] | None = None


class Corpus:
    """Share the encoder pass across both indexes. Keep membership disjoint."""

    def __init__(
        self,
        encoder,
        peers: list[Chunk],
        references: list[Chunk],
        batch: int,
        reference_queries=None,
    ):
        faiss.omp_set_num_threads(2)
        self.peers = peers
        self.references = references
        self.reference_queries = peers if reference_queries is None else reference_queries
        texts = list(dict.fromkeys(c.text for c in peers + references + self.reference_queries))
        self.vectors = {}
        if texts:
            vectors = np.ascontiguousarray(
                encoder.encode(
                    texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False
                ),
                dtype="float32",
            )
            if not np.isfinite(vectors).all() or not np.allclose(
                np.linalg.norm(vectors, axis=1), 1, atol=1e-5
            ):
                raise ValueError("Encoder returned invalid vectors")
            self.vectors = dict(zip(texts, vectors))
        self.indexes = []
        for chunks in (peers, references):
            if not chunks:
                self.indexes.append(None)
                continue
            matrix = self.matrix(chunks)
            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix)
            self.indexes.append(index)

    def matrix(self, chunks):
        return np.stack([self.vectors[c.text] for c in chunks])

    def candidates(self, cfg: Settings, external=False):
        index = self.indexes[int(external)]
        if index is None:
            return
        target = self.references if external else self.peers
        queries = self.reference_queries if external else self.peers
        for start in range(0, len(queries), cfg.batch_size):
            batch = queries[start : start + cfg.batch_size]
            limits, values, indices = index.range_search(self.matrix(batch), cfg.threshold - 1e-5)
            for i, q in enumerate(batch):
                for j in range(limits[i], limits[i + 1]):
                    s = target[indices[j]]
                    if not external and q.doc == s.doc:
                        continue
                    exact = q.text == s.text
                    sim = 1.0 if exact else min(1.0, float(values[j]))
                    if exact or sim >= cfg.threshold:
                        yield q, s, sim, exact

    def search(
        self, docs: dict[str, Document], cfg: Settings, external=False
    ) -> dict[str, list[Hit]]:
        winners = defaultdict(dict)
        fragments = defaultdict(list)
        partial = set()
        queries = self.reference_queries if external else self.peers
        targets = self.references if external else self.peers
        for q, s, clip in embedded(queries, targets, docs):
            partial.add((q.doc, q.ids[0], s.doc))
            fragments[q.doc].append(Hit(q, s, 1.0, True, q.ids, clip))
        bodies = {name: tuple(a.clean for a in d.atoms) for name, d in docs.items()}
        for q, s, sim, exact in self.candidates(cfg, external):
            query, source = docs[q.doc], docs[s.doc]
            qlen = sum(query.atoms[i].words for i in q.ids)
            slen = sum(source.atoms[i].words for i in s.ids)
            if not exact and min(qlen, slen) < cfg.min_semantic_words:
                continue
            if exact and bodies[q.doc] != bodies[s.doc]:
                if qlen < 4 or (qlen < 7 and not q.text.endswith((".", "?", "!"))):
                    continue
            supported = []
            for i in q.ids:
                # A context hit must have local support for each credited sentence.
                if not exact and (q.doc, i, s.doc) in partial:
                    continue
                a = query.atoms[i]
                local = max(
                    float(self.vectors[a.clean] @ self.vectors[source.atoms[j].clean])
                    for j in s.ids
                )
                if exact or (len(q.ids) == len(s.ids) == 1) or local >= cfg.context_floor:
                    supported.append(i)
            hit = Hit(q, s, sim, exact, tuple(supported))
            for i in supported:
                key = (s.doc, i)
                old = winners[q.doc].get(key)
                if old is None or rank(hit) > rank(old):
                    winners[q.doc][key] = hit
        results = {}
        for name in sorted(winners.keys() | fragments.keys()):
            selected = set(winners[name].values())
            for h in fragments[name]:
                best = winners[name].get((h.source.doc, h.query.ids[0]))
                if not best or not best.exact:
                    selected.add(h)
            results[name] = sorted(
                selected,
                key=lambda h: (-h.cosine, h.source.doc, h.query.ids, h.source.ids, h.clip or ()),
            )
        return results


def rank(h: Hit):
    # Longest exact excerpt first, shortest semantic evidence in a tie.
    size = len(h.query.ids) + len(h.source.ids)
    return (h.exact, h.cosine, size if h.exact else -size, -h.query.ids[0], -h.source.ids[0])


def credited_words(doc: Document, hits: list[Hit]) -> int:
    """Take the union per atom, including several overlapping partial sources."""
    whole = {i for h in hits if not h.clip for i in h.supported}
    partial = defaultdict(set)
    for hit in hits:
        if hit.clip:
            i = hit.query.ids[0]
            if i not in whole:
                partial[i].update(range(*hit.clip[:2]))
    return sum(doc.atoms[i].words for i in whole) + sum(len(v) for v in partial.values())


def coverage(doc: Document, hits: list[Hit]) -> float | None:
    total = sum(a.words for a in doc.atoms)
    return round(100 * credited_words(doc, hits) / total, 2) if total else None
