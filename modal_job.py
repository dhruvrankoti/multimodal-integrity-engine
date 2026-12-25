"""Optional one-shot CPU verification. Run with modal run modal_job.py."""

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
app = modal.App("integrity-public-benchmark")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libgomp1")
    .add_local_file(HERE / "constraints.txt", "/opt/engine/constraints.txt", copy=True)
    .add_local_file(HERE / "requirements.txt", "/opt/engine/requirements.txt", copy=True)
    .run_commands(
        "cd /opt/engine && python -m pip install -r requirements.txt pyarrow==19.0.1 && python -m pip check"
    )
    .env(
        {"PYTHONPATH": "/opt/engine", "INTEGRITY_MODELS": "/tmp/weights", "HF_HUB_DISABLE_XET": "1"}
    )
)
# Explicit paths only. Never mount the project root, input folder, reports or credentials.
for name in (
    "src/__init__.py",
    "src/types.py",
    "src/config.py",
    "src/engine.py",
    "src/ingest.py",
    "src/matching.py",
    "src/verbatim.py",
    "src/prepare.py",
    "src/style.py",
    "src/report.py",
    "src/models.py",
    "scripts/__init__.py",
    "scripts/benchmark.py",
    "config/defaults.toml",
    "run_integrity_check.py",
):
    image = image.add_local_file(HERE / name, "/opt/engine/" + name)


@app.function(image=image, cpu=4.0, memory=6144, timeout=600, max_containers=1, retries=0)
def verify(public_files: dict[str, bytes]):
    import platform
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    sys.path.insert(0, "/opt/engine")
    from scripts.benchmark import benchmark
    from src.models import download

    download()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for name, content in public_files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Invalid public fixture path")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        subprocess.run(
            [
                sys.executable,
                "/opt/engine/run_integrity_check.py",
                "--input_dir",
                str(root / "sample_submissions"),
                "--reference_dir",
                str(root / "reference_data"),
                "--output_dir",
                str(root / "reports"),
            ],
            check=True,
        )
        results = benchmark(root / "cache")
        return {
            "runtime": dict(
                python=platform.python_version(),
                machine=platform.machine(),
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            ),
            "mrpc": results,
            "reports": {p.name: p.read_bytes() for p in (root / "reports").iterdir()},
        }


@app.local_entrypoint()
def main():
    import hashlib

    # Restrict transfer to the public demo frozen by scripts/build_dataset.py.
    # Dataset annotations, other submissions and the archive downloads stay local.
    manifest = json.loads((HERE / "sample_submissions/dataset_manifest.json").read_text("utf8"))
    samples = {r["id"]: r["sha256"] for r in manifest["submissions"]}
    refs = {n: r["sha256"] for n, r in manifest["references"].items()}
    payload = {}
    for directory, hashes in [("sample_submissions", samples), ("reference_data", refs)]:
        for name, digest in hashes.items():
            path = HERE / directory / name
            if Path(name).name != name or path.is_symlink():
                raise ValueError("Unexpected demo filename")
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Changed public fixture. Check your local files.")
            payload[directory + "/" + name] = data
    result = verify.remote(payload)
    output = HERE / "modal_output"
    output.mkdir(exist_ok=True)
    for name, data in result.pop("reports").items():
        if Path(name).name != name:
            raise ValueError("Unsafe report name")
        (output / name).write_bytes(data)
    (output / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["mrpc"]["test_default"])
    print("Saved reports and measurements under modal_output/")
