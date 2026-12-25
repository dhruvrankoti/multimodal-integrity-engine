"""Compare downloaded Modal artifacts against the last local run, with no network calls."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "reports"
REMOTE = ROOT / "modal_output"


def load(path):
    return json.loads(path.read_text("utf8"))


def main():
    local = load(LOCAL / "batch_summary.json")
    cloud = load(REMOTE / "batch_summary.json")
    metrics = load(REMOTE / "benchmark.json")
    mrpc = load(ROOT / "docs/mrpc.json")

    def timeless(d):
        return {k: v for k, v in d.items() if k not in ("timings", "elapsed_seconds")}

    if timeless(local) != timeless(cloud) or timeless(mrpc) != timeless(metrics["mrpc"]):
        raise ValueError("Summary or MRPC measurement disagreement. Inspect both runs.")
    if load(LOCAL / "similarity_matrix.json") != load(REMOTE / "similarity_matrix.json"):
        raise ValueError("Different similarity matrices")
    offsets = [0]
    similarities = [0]
    changed = []
    for row in local["documents"]:
        name = row["document_id"] + ".json"
        a, b = [load(folder / name) for folder in (LOCAL, REMOTE)]
        if a != b:
            changed.append(name)
        for left, right in zip(a["transcript"], b["transcript"], strict=True):
            offsets.extend(abs(left[k] - right[k]) for k in ("start_seconds", "end_seconds"))
        for kind in ("peer_matches", "multimodal_matches", "external_matches"):
            for left, right in zip(a[kind], b[kind], strict=True):
                if (
                    left["matched_file"] != right["matched_file"]
                    or left["method"] != right["method"]
                ):
                    raise ValueError(f"Different evidence ordering in {name}")
                similarities.append(abs(left["similarity_score"] - right["similarity_score"]))
    result = dict(
        runtime=metrics["runtime"],
        stages=cloud["timings"],
        evaluated=cloud["evaluated"],
        classifier_cutoff=cloud["settings"]["ai_review"],
        matrix_equal=True,
        batch_summary_equal_except_time=True,
        mrpc_equal_except_time=True,
        mrpc_test=metrics["mrpc"]["test_default"],
        mrpc_seconds=metrics["mrpc"]["elapsed_seconds"],
        differing_document_json=changed,
        max_transcript_boundary_delta_seconds=round(max(offsets), 4),
        max_similarity_delta=round(max(similarities), 7),
    )
    print(json.dumps(result, indent=2))
    (ROOT / "docs/modal.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
