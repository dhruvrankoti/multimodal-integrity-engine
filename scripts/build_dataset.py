"""Build the public records and three controlled assessment cases."""

import argparse
import hashlib
import itertools
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

from bs4 import BeautifulSoup
from docx import Document
from docx.shared import Pt
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text("utf8"))
OUT = ROOT / "sample_submissions"
KB = ROOT / "reference_data"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire(cache, name):
    info = SOURCES[name]
    path = cache / name
    if not path.is_file():
        print("Downloading", name, flush=True)
        tmp = path.with_suffix(".partial")
        request = urllib.request.Request(
            info["url"],
            headers={"User-Agent": "PublicRecordBenchmark/1.0 (research source verification)"},
        )
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        if digest(tmp) != info["sha256"]:
            raise ValueError(
                f"Upstream bytes changed for {name}. Inspect the source before updating the lock."
            )
        tmp.replace(path)
    if digest(path) != info["sha256"]:
        raise ValueError(f"Source checksum failed for {name}")
    return path


def article(cache, key):
    page = BeautifulSoup(
        acquire(cache, key + "press.html").read_bytes(), "html.parser", from_encoding="utf-8"
    )

    def paras(selector):
        text = [
            " ".join(p.get_text(" ", strip=True).split()).removesuffix("/p>")
            for p in page.select(selector)
        ]
        return [p for p in text if p and p != "###"]

    abstract = paras(".forall-body p")[0]
    if key == "holiday":
        return abstract, []
    speech = paras(".field-name-field-transcript p")
    if not speech[0].startswith("Remarks of President") or len(speech) < 5:
        raise ValueError(f"Unexpected markup on {key} release")
    return abstract, speech[1:]


def write_docx(path, paragraphs, author="Office of the Press Secretary"):
    doc = Document()
    doc.core_properties.author = author
    doc.styles["Normal"].font.size = Pt(11)
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)
    doc.save(path)


def write_pdf(path, paragraphs):
    document = SimpleDocTemplate(
        str(path),
        title="Building Upon the Legacy of Labor Day",
        author="Office of the Press Secretary",
    )
    style = getSampleStyleSheet()["BodyText"]
    style.fontName = "Times-Roman"
    style.fontSize = 12
    style.leading = 16
    story = []
    for paragraph in paragraphs:
        story.extend([Paragraph(escape(paragraph), style), Spacer(1, 9)])
    document.build(story)


def cut(source, target, start, end):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(round(end - start, 3)),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-vf",
            "scale=640:-2",
            "-c:v",
            "libx264",
            "-crf",
            "24",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".sources")
    cache = parser.parse_args().cache
    for directory in (cache, OUT, KB):
        directory.mkdir(parents=True, exist_ok=True)
    rows = {}
    pairs = []
    references = {}

    def add(name, source, kind, *, role="published", status="ok", **metadata):
        rows[name] = dict(
            id=name,
            type=Path(name).suffix[1:],
            status=status,
            role=role,
            provenance=kind,
            url=SOURCES[source]["url"] if source else None,
            source_sha256=SOURCES[source]["sha256"] if source else None,
            sha256=digest(OUT / name),
            peer_sources={},
            external_sources=[],
            **metadata,
        )

    federal = sorted(n for n in SOURCES if n.endswith(".pdf"))
    for name in federal:
        # These are original PDFs. Reuse the exact bundled originals when available.
        if not (OUT / name).is_file() or digest(OUT / name) != SOURCES[name]["sha256"]:
            shutil.copyfile(acquire(cache, name), OUT / name)
        add(name, name, "Original Federal Reserve statement and implementation note, unchanged")
    for a, b in itertools.combinations(federal, 2):
        pairs.append([a, b, "institutional_reuse"])
    releases = {
        key: article(cache, key)
        for key in ("labor", "middle", "parks", "market", "cures", "holiday")
    }
    for key in ("labor", "middle", "parks", "market", "cures"):
        abstract, paragraphs = releases[key]
        name = key + (".pdf" if key == "labor" else ".docx")
        (write_pdf if key == "labor" else write_docx)(OUT / name, paragraphs)
        add(
            name,
            key + "press.html",
            "Published White House remarks, reflowed from transcript paragraphs",
            passages=paragraphs,
        )
        if key == "parks":
            summary = key + "-brief.docx"
            write_docx(OUT / summary, [abstract])
            add(
                summary,
                key + "press.html",
                "Original press office summary, reflowed from opening paragraph",
                passages=[abstract],
            )
            pairs.append([name, summary, "official_summary"])
    for key, start, end, paragraph, omit in [
        ("labor", 23.94, 52.85, 1, 0),
        ("middle", 43.74, 72.13, 2, 1),
    ]:
        name = key + ".mp4"
        cut(acquire(cache, name), OUT / name, start, end)
        quote = releases[key][1][paragraph].split(". ", omit)[-1]
        add(
            name,
            name,
            "Original archived video and natural speech, time cut and transcode only",
            clip_seconds=[start, end],
            passages=[quote],
            script_url=SOURCES[key + "press.html"]["url"],
            archive_page=SOURCES[key + "press.html"]["url"].replace(
                "the-press-office", "photos-and-video/video"
            ),
        )
        pairs.append([name, key + (".pdf" if key == "labor" else ".docx"), "cross_modal"])
    duplicate = "parks-copy.docx"
    shutil.copyfile(OUT / "parks-brief.docx", OUT / duplicate)
    add(
        duplicate,
        "parkspress.html",
        "Byte-for-byte copy of parks-brief.docx",
        role="copy",
        passages=rows["parks-brief.docx"]["passages"],
    )
    pairs.extend(
        [
            ["parks-brief.docx", duplicate, "exact_copy"],
            ["parks.docx", duplicate, "official_summary"],
        ]
    )

    memo = [
        "The depot sends a van to every collection point at six each evening. Last Tuesday, "
        "three of those vans came back with fewer than ten parcels each. The drivers still "
        "spent forty minutes waiting for the last shop to close.",
        "For the next four weeks, let each shop report its parcel count at five. A dispatcher "
        "can combine two stops when the parcels fit in one van and both shops agree to the "
        "revised pickup time. Keep a spare van at the depot for late orders.",
        "We should track the cost per collected parcel alongside the number of missed pickups. "
        "A cheaper route is a poor bargain if merchants have to issue refunds. Compare each "
        "Tuesday with the previous four Tuesdays and record any road closures before deciding "
        "whether to extend the trial.",
    ]
    write_docx(OUT / "depot.docx", memo, author="OpenAI Codex")
    add(
        "depot.docx",
        None,
        "LLM-generated logistics memo written by Codex for this assessment.",
        role="llm",
        passages=memo,
    )
    (OUT / "empty.pdf").write_bytes(b"")
    add(
        "empty.pdf",
        None,
        "Intentional zero-byte upload",
        role="fault",
        status="skipped",
        expected_warning="empty_file",
    )

    for left, right, kind in pairs:
        rows[left]["peer_sources"][right] = kind
        rows[right]["peer_sources"][left] = kind
    for key, text, links in [
        ("middle", releases["middle"][1][2:4], ["middle.docx", "middle.mp4"]),
        ("labor", releases["labor"][1][1:3], ["labor.pdf", "labor.mp4"]),
        ("holiday", [releases["holiday"][0]], []),
    ]:
        name = key + "-archive.txt"
        (KB / name).write_text("\n".join(text) + "\n", encoding="utf8", newline="\n")
        references[name] = dict(
            url=SOURCES[key + "press.html"]["url"], sha256=digest(KB / name), passages=text
        )
        for source in links:
            rows[source]["external_sources"].append(name)
    manifest = dict(
        provenance="Twelve federal records, one copy, one LLM example and a zero-byte PDF. Relationships describe source reuse, not misconduct.",
        institutional_evidence="Consistent with its statutory mandate, the Committee seeks to foster maximum employment and price stability.",
        peer_pairs=pairs,
        references=references,
        submissions=list(rows.values()),
    )
    (OUT / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(f"{len(rows)} submissions, {len(pairs)} source links, {len(references)} references")


if __name__ == "__main__":
    main()
