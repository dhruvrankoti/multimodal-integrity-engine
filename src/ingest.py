"""File-level failures are isolated. Warnings are stable, path-free reason codes."""

import json
import logging
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

from .models import recognizer
from .types import Block, Document

LOG = logging.getLogger(__name__)
FORMATS = {".pdf", ".docx", ".mp4"}


class Unreadable(Exception):
    """A file is missing a usable content stream."""


def pdf(path: Path, doc: Document):
    import pymupdf

    with pymupdf.open(path) as source:
        if not source.is_pdf or source.needs_pass:
            raise Unreadable("locked_or_invalid_pdf")
        if source.is_repaired:
            doc.warnings.append("pdf_repaired")
        for number, page in enumerate(source, 1):
            found = False
            last_line = None
            for x0, y0, x1, y1, raw, index, kind in page.get_text("blocks", sort=True):
                if kind or not raw.strip():
                    continue
                found = True
                edge = (
                    "top"
                    if y1 <= page.rect.height * 0.12
                    else "bottom"
                    if y0 >= page.rect.height * 0.88
                    else ""
                )
                loc = {"page": number, "block": index + 1}
                if edge and re.fullmatch(
                    r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", raw.strip(), re.I
                ):
                    doc.excluded.append({"reason": "page_number", **loc})
                    continue
                # Some publishers emit each wrapped line as its own PDF block.
                # Keep page-local contiguous geometry and both original block IDs.
                single = len(raw.strip().splitlines()) == 1
                if (
                    single
                    and last_line
                    and not edge
                    and 0 <= y0 - last_line[0] <= 9
                    and x0 <= last_line[1] + 8
                    and abs(x0 - last_line[1]) < 55
                    and last_line[2] >= page.rect.width * 0.74
                    and not doc.blocks[-1].text.rstrip().endswith((".", "?", "!", ":"))
                    and not doc.blocks[-1].margin
                ):
                    previous = doc.blocks[-1]
                    doc.blocks[-1] = Block(
                        previous.text + raw, dict(previous.location, block_end=index + 1)
                    )
                else:
                    doc.blocks.append(Block(raw, loc, edge))
                last_line = (y1, x0, x1) if single else None
            if not found:
                doc.warnings.append(f"no_text_page_{number}")
        # Count pages, so two identical lines on one page do not trigger removal.
        pages = defaultdict(set)
        for b in doc.blocks:
            if b.margin and len(b.text.split()) <= 16:
                pages[b.margin, margin_key(b)].add(b.location["page"])
        kept = []
        removed = []
        for b in doc.blocks:
            if b.margin and len(pages[b.margin, margin_key(b)]) >= max(2, 0.6 * len(source)):
                removed.append({"reason": "running_margin", **b.location})
            else:
                kept.append(b)
        if kept:
            doc.blocks = kept
            doc.excluded.extend(removed)


def margin_key(block):
    # Mask only explicit page counters. Digits inside business claims are evidence.
    text = " ".join(block.text.casefold().split())
    return re.sub(r"\bpage\s+\d+(?:\s+of\s+\d+)?$", "page #", text)


def word(path: Path, doc: Document):
    import docx
    from docx.text.paragraph import Paragraph

    source = docx.Document(path)
    section = 1
    paragraph = table = 0
    for item in source.iter_inner_content():
        if isinstance(item, Paragraph):
            paragraph += 1
            if item.text.strip():
                doc.blocks.append(Block(item.text, {"paragraph": paragraph, "section": section}))
            if item._p.xpath("./w:pPr/w:sectPr"):
                section += 1
        else:
            table += 1
            extract_table(doc, item, {"section": section, "table": table})


def extract_table(doc, table, parent):
    """Keep the complete cell path for nested tables. Ignore duplicated merged cells."""
    seen = set()
    for r, row in enumerate(table.rows, 1):
        for c, cell in enumerate(row.cells, 1):
            if cell._tc in seen:
                continue
            seen.add(cell._tc)
            loc = dict(parent, row=r, column=c)
            for n, p in enumerate(cell.paragraphs, 1):
                if p.text.strip():
                    doc.blocks.append(Block(p.text, dict(loc, paragraph=n)))
            for number, nested in enumerate(cell.tables, 1):
                path = loc.get("parent_cells", []) + [[loc["table"], r, c]]
                extract_table(
                    doc, nested, dict(section=parent["section"], table=number, parent_cells=path)
                )


def media(command, timeout=90):
    if not shutil.which(command[0]):
        raise Unreadable(f"missing_{command[0]}")
    result = subprocess.run(command, capture_output=True, timeout=timeout)
    if result.returncode:
        raise Unreadable("invalid_media")
    return result.stdout


def movie(path: Path, doc: Document):
    source = str(path.resolve())
    info = json.loads(
        media(
            [
                "ffprobe",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-show_entries",
                "stream=codec_type,start_time:format=start_time,duration",
                "-of",
                "json",
                source,
            ]
        )
    )
    streams = info.get("streams", [])
    if not any(s["codec_type"] == "video" for s in streams):
        raise Unreadable("no_video_stream")
    tracks = [s for s in streams if s["codec_type"] == "audio"]
    if not tracks:
        raise Unreadable("no_audio_stream")
    base = float(info.get("format", {}).get("start_time", 0))
    errors = []
    for index, track in enumerate(tracks):
        offset = max(0, float(track.get("start_time", base)) - base)
        try:
            blocks = transcribe_track(source, index, offset)
        except Unreadable as exc:
            if str(exc).startswith("missing_"):
                raise
            errors.append(str(exc))
            continue
        if len(tracks) > 1:
            doc.warnings.append(f"selected_audio_track_{index + 1}_of_{len(tracks)}")
        doc.blocks.extend(blocks)
        return
    raise Unreadable(next((e for e in errors if e != "silent_audio"), errors[0]))


def transcribe_track(source, index, offset):
    blocks = []
    raw = media(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-i",
            source,
            "-map",
            f"0:a:{index}",
            "-t",
            "601",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ]
    )
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    duration = samples.size / 16000
    if duration > 600:
        raise Unreadable("over_ten_minute_audio_limit")
    if not samples.size or np.max(np.abs(samples)) < 0.001:
        raise Unreadable("silent_audio")
    try:
        model = recognizer()
    except (RuntimeError, OSError, ValueError) as exc:
        raise Unreadable("missing_or_invalid_asr_model") from exc
    segments, _ = model.transcribe(
        samples,
        language="en",
        beam_size=3,
        temperature=0,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    for i, s in enumerate(segments, 1):
        start, end = max(0, s.start), min(duration, s.end)
        if s.text.strip() and end > start:
            blocks.append(
                Block(
                    s.text.strip(),
                    {
                        "audio_track": index + 1,
                        "segment": i,
                        "start_seconds": round(start + offset, 3),
                        "end_seconds": round(end + offset, 3),
                    },
                )
            )
    if not blocks:
        raise Unreadable("no_speech_detected")
    return blocks


def read(path: Path) -> Document:
    doc = Document(path.name)
    try:
        if not path.stat().st_size:
            raise Unreadable("empty_file")
        if doc.kind == ".txt":
            doc.blocks = [
                Block(line, {"line": n})
                for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1)
                if line.strip()
            ]
        else:
            {".pdf": pdf, ".docx": word, ".mp4": movie}[doc.kind](path, doc)
        if not doc.blocks:
            raise Unreadable("no_extractable_text")
    except Exception as exc:
        doc.blocks.clear()
        reason = (
            str(exc)
            if isinstance(exc, Unreadable)
            else f"cannot_read_{doc.kind[1:]}_{type(exc).__name__}"
        )
        doc.status = (
            "error" if reason.startswith("missing_") or isinstance(exc, ImportError) else "skipped"
        )
        doc.warnings.append(reason)
    for warning in doc.warnings:
        LOG.warning(json.dumps({"file": doc.name, "warning": warning}))
    return doc
