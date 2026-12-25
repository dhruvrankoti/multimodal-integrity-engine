"""Load once per process and reuse predictions for evaluation across cutoffs."""

import time
from dataclasses import dataclass, replace
from pathlib import Path

from .config import Settings
from .ingest import FORMATS, read
from .matching import Corpus
from .models import encoder
from .prepare import prepare
from .types import Document


@dataclass
class Batch:
    submissions: list[Document]
    references: list[Document]
    external_queries: list[Document]
    corpus: Corpus
    timings: dict

    def predict(self, cfg: Settings):
        docs = {d.name: d for d in self.submissions + self.references}
        external = {d.name: d for d in self.external_queries + self.references}
        return self.corpus.search(docs, cfg), self.corpus.search(external, cfg, external=True)


def build(folder: Path, kb: Path, cfg: Settings) -> Batch:
    start = time.perf_counter()
    if not folder.is_dir() or not kb.is_dir():
        raise ValueError("Check the input and reference directories.")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FORMATS)
    if not files:
        raise ValueError("Input contains no PDF, DOCX or MP4 files.")
    submissions = [read(p) for p in files]
    refs = [read(p) for p in sorted(kb.iterdir()) if p.is_file() and p.suffix.lower() == ".txt"]
    extracted = time.perf_counter()
    model = encoder()
    # Peer document frequencies must never hide a local reference match.
    queries = [
        replace(d, excluded=list(d.excluded), warnings=list(d.warnings), atoms=[])
        for d in submissions
    ]
    peers = prepare(submissions, model.tokenizer, cfg)
    external_windows = prepare(queries, model.tokenizer, cfg, peer=False)
    external = prepare(refs, model.tokenizer, cfg, peer=False)
    prepared = time.perf_counter()
    vectors = Corpus(model, peers, external, cfg.batch_size, external_windows)
    indexed = time.perf_counter()
    timings = dict(
        ingest_seconds=round(extracted - start, 3),
        model_and_preparation_seconds=round(prepared - extracted, 3),
        embedding_and_index_seconds=round(indexed - prepared, 3),
    )
    return Batch(submissions, refs, queries, vectors, timings)
