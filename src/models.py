"""Pin the CPU models. Only the setup command needs network access."""

import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("INTEGRITY_MODELS", ROOT / ".models"))
MODELS = {
    "encoder": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "1_Pooling/config.json config.json config_sentence_transformers.json model.safetensors modules.json sentence_bert_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt",
    ),
    "authorship": (
        "fakespot-ai/roberta-base-ai-text-detection-v1",
        "f9cdb14d1f8b105f597d80fa7b56f20c6ea0e9db",
        "config.json merges.txt model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json",
    ),
    "verifier": (
        "Tamarillo/ai-text-forensics-guard-tiny-en",
        "e7d08c687ca5301d5770a096e775c2b3fec4baa6",
        "config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json",
    ),
    "asr": (
        "Systran/faster-whisper-tiny.en",
        "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
        "config.json model.bin tokenizer.json vocabulary.txt",
    ),
}


def directory(name: str) -> Path:
    return CACHE / name / MODELS[name][1]


def download() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    for name, (repo, revision, files) in MODELS.items():
        for file in files.split():
            print(f"Checking {repo}/{file}", flush=True)
            hf_hub_download(repo, file, revision=revision, local_dir=directory(name), token=False)


def require(name: str) -> str:
    folder = directory(name)
    for file in MODELS[name][2].split():
        if not (folder / file).is_file() or not (folder / file).stat().st_size:
            raise RuntimeError(f"Missing {name} model. Run python -m src.models online.")
    return str(folder)


@lru_cache(maxsize=1)
def encoder():
    path = require("encoder")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return SentenceTransformer(path, device="cpu", local_files_only=True)


@lru_cache(maxsize=1)
def recognizer():
    path = require("asr")
    from faster_whisper import WhisperModel

    return WhisperModel(
        path, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
    )


@lru_cache(maxsize=1)
def classifier():
    """Load only the pinned safe tensors and verify the positive class by name."""
    path = require("authorship")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True
    ).eval()
    labels = model.config.label2id
    if set(labels) != {"AI", "Human"} or set(labels.values()) != {0, 1}:
        raise ValueError("Unexpected authorship label mapping")
    return tokenizer, model, labels["AI"]


@lru_cache(maxsize=1)
def verifier():
    """Load a second, independent architecture for uncertain short texts."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = require("verifier")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        reference_compile=False,
    ).eval()
    labels = model.config.label2id
    if set(labels) != {"ai_generated", "human"} or set(labels.values()) != {0, 1}:
        raise ValueError("Unexpected verifier labels")
    return tokenizer, model, labels["ai_generated"]


if __name__ == "__main__":
    download()
    import numpy as np

    vectors = encoder().encode(["first sentence", "another phrase"], normalize_embeddings=True)
    assert vectors.shape == (2, 384) and np.allclose(np.linalg.norm(vectors, axis=1), 1)
    recognizer()
    classifier()
    verifier()
    print("MiniLM, Whisper and the two writing models loaded successfully on CPU.")
