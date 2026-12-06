"""Import a PCDS ``label.txt`` into VisionFare ground-truth CSVs.

    PYTHONPATH=src python scripts/import_pcds.py path/to/scene/label.txt
    PYTHONPATH=src python scripts/import_pcds.py path/to/scene --output data/ground_truth

The PCDS dataset is downloaded separately (see the PCDS repository).  This
script only converts its labels; it never downloads videos.  Each generated
CSV has the exact header ``scripts/evaluate.py`` requires, with counts taken
verbatim from PCDS and lighting/crowd level derived from the VideoType index.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from visionfare.evaluation.pcds import (
    PcdsImportError,
    parse_pcds_label_text,
    write_ground_truth,
)


def _label_path(source: Path) -> Path:
    if source.is_file():
        return source
    if source.is_dir():
        candidate = source / "label.txt"
        if candidate.is_file():
            return candidate
    raise PcdsImportError(f"no label.txt found at {source}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "source",
        help="a PCDS label.txt file or a scene directory containing one",
    )
    parser.add_argument(
        "--output",
        default="data/ground_truth",
        help="directory for the generated ground-truth CSVs",
    )
    args = parser.parse_args(argv)

    source = Path(args.source)
    try:
        label_path = _label_path(source)
        clips = parse_pcds_label_text(label_path.read_text(encoding="utf-8"))
        written = write_ground_truth(clips, args.output)
    except (OSError, PcdsImportError, ValueError) as exc:
        print(f"import_pcds: {exc}", file=sys.stderr)
        return 1

    print(f"imported {len(written)} clip(s) from {label_path}")
    for path in written:
        print(f"  {path}")
    print(
        "place the matching PCDS RGB videos in data/videos/ (clip id = file "
        "stem) and run scripts/run_video.py + scripts/evaluate.py"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Keep the imported exception name available to callers/tests.
__all__ = ["PcdsImportError"]
PY