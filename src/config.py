import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from .models import ROOT


@dataclass(frozen=True)
class Settings:
    threshold: float
    context_floor: float
    max_tokens: int
    batch_size: int
    common_documents: int
    min_semantic_words: int
    medium_coverage: int
    high_coverage: int
    min_risk_words: int
    ai_review: float
    short_primary: float
    short_confirm: float
    medium_primary: float
    medium_confirm: float

    def __post_init__(self):
        for field in fields(self):
            types = (int, float) if field.type is float else (int,)
            if type(getattr(self, field.name)) not in types:
                raise ValueError(f"Invalid numeric type for {field.name}")
        if not (0 < self.threshold <= 1 and 0 <= self.context_floor <= 1):
            raise ValueError("Similarity cutoffs must be in (0,1] and context floor in [0,1].")
        if not (
            16 <= self.max_tokens <= 254 and self.batch_size > 0 and self.common_documents >= 2
        ):
            raise ValueError("Invalid window, batch or common document count.")
        if not (
            0 < self.medium_coverage < self.high_coverage <= 100
            and 0 <= self.ai_review <= 100
            and 0 <= self.short_primary <= 100
            and 0 <= self.short_confirm <= 100
            and 0 <= self.medium_primary <= 100
            and 0 <= self.medium_confirm <= 100
            and self.min_risk_words > 0
            and self.min_semantic_words > 0
        ):
            raise ValueError("Invalid risk or evidence parameters.")


def settings(path: Path = ROOT / "config/defaults.toml") -> Settings:
    return Settings(**tomllib.loads(path.read_text(encoding="utf8")))
