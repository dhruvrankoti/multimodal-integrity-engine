"""Run the local batch audit. Only model setup needs a network connection."""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from src.config import settings
from src.models import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--reference_dir", type=Path, default=ROOT / "reference_data")
    parser.add_argument("--config", type=Path, default=ROOT / "config/defaults.toml")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        from src.engine import build
        from src.report import publish

        cfg = settings(args.config)
        if args.threshold is not None:
            cfg = replace(cfg, threshold=args.threshold)
        if args.output_dir.resolve() in (args.input_dir.resolve(), args.reference_dir.resolve()):
            raise ValueError("Use a separate directory for reports.")
        summary = publish(build(args.input_dir, args.reference_dir, cfg), args.output_dir, cfg)
    except ImportError as exc:
        parser.exit(
            2, f"Dependency error ({exc}). Install requirements.txt and run python -m src.models.\n"
        )
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        parser.exit(2, f"Cannot run audit: {exc}\n")
    print(
        f"Scored {summary['evaluated']}/{summary['files']}. Open {args.output_dir / 'batch_summary.md'}"
    )
    return 1 if any(d["status"] == "error" for d in summary["documents"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
