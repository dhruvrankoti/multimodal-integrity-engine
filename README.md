# Multimodal submission integrity engine

Compare PDF, DOCX and MP4 submissions with each other and a local reference library. Each match includes both passages and the page, paragraph or timestamp needed to check it.

## Run locally

Use 64-bit Python 3.11. Install FFmpeg and ffprobe with `winget install Gyan.FFmpeg` on Windows or `sudo apt install ffmpeg` on Ubuntu. Reopen the terminal.

Run `python setup_env.py` once (`python3.11 setup_env.py` on Linux). Setup installs dependencies and downloads four pinned models. Inference runs offline on CPU.

Activate the environment with `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on Linux. Then run from the repository root.

```bash
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

Open the [batch summary](reports/batch_summary.md) for individual Markdown reports, JSON results and the similarity matrix. Expect **14 of 15 files scored**. The empty PDF tests error handling.

## How it works

```mermaid
flowchart LR
    A[PDF and DOCX] --> C[Located passages]
    B[MP4] -->|FFmpeg and Whisper| C
    C --> D[MiniLM embeddings]
    D --> E[FAISS peer and reference search]
    A --> H[Writing review]
    C --> F[Exact wording]
    E --> G[Coverage and citations]
    F --> G
```

The engine keeps original text alongside overlapping windows of up to 224 tokens. It searches normalized vectors at cosine ≥ 0.75, excludes self-matches and checks exact wording separately. Text shared by four distinct document bodies is discounted in peer comparisons.

**Coverage** is the percentage of eligible words in the query supported by at least one match. Each word counts once. For example, [Labor Day](reports/labor.mp4.md) matches 58 of 73 spoken words to page 1 of the PDF. That covers 79.45% of the clip and 8.27% of the PDF.

## Assumptions

Speech is English. PDFs need a text layer. External search covers only `reference_data/`. The higher of peer and reference coverage sets the review tier at 15% and 50%, with a 20-word minimum.

Writing review uses [RoBERTa](https://huggingface.co/fakespot-ai/roberta-base-ai-text-detection-v1) and, for some short passages, [ModernBERT](https://huggingface.co/Tamarillo/ai-text-forensics-guard-tiny-en). It skips speech and texts under 60 words. Check `ai_indicator.review` for the decision. The score is uncalibrated and never affects overlap risk. Both models missed the [133-word memo](reports/depot.docx.md).

## Evaluation

Run `python -m pytest -q` for tests and `python -m scripts.evaluate` for metrics. Four optional tests need `scripts/requirements-extra.txt`. The engine found all 11 known peer links and flagged one unrelated pair. On a fresh set of 120 short business pairs, writing review flagged 19 generated texts and no human texts. See [evaluation and failure analysis](EVALUATION.md) and [data sources](docs/DATA.md).

## Scaling to 10,000 submissions

Store uploads in object storage and queue their IDs. CPU workers parse documents while GPU workers transcribe clips and batch embeddings. Cache by content hash and model version. Store locations in PostgreSQL and retry failed jobs independently.

At 40 passages per file, 400,000 float32 vectors need 614 MB before index overhead. For larger batches, use Qdrant with HNSW, then rescore candidates exactly. Compare recall against FAISS Flat before switching.

Speech likely dominates latency. At 10× real time, four GPUs need about 25 minutes for 2,000 half-minute clips. At an assumed $1 per GPU-hour, that costs $1.67 for transcription alone. These are estimates.

**Tool disclosure** — Codex designed and implemented the pipeline, wrote the tests and documentation, and ran the evaluation.
