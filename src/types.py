"""The location dictionary names the source unit. Offsets are local to its raw text."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Block:
    text: str
    location: dict
    margin: str = ""


@dataclass
class Document:
    name: str
    blocks: list[Block] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)
    atoms: list["Atom"] = field(default_factory=list)
    status: str = "ok"

    @property
    def kind(self):
        return Path(self.name).suffix.lower()


@dataclass(frozen=True)
class Atom:
    block: Block
    start: int
    end: int
    clean: str
    words: int

    @property
    def original(self):
        return self.block.text[self.start : self.end]


@dataclass(frozen=True)
class Chunk:
    doc: str
    ids: tuple[int, ...]
    text: str
