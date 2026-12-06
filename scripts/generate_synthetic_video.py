"""Generate a synthetic doorway video for pipeline wiring tests.

This creates moving person-like rectangles only. It is useful for checking that
detection, tracking, crossing, logging and annotation run end to end, but it is
not evidence of real-world detection accuracy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def generate(
    path: Path,
    *,
    frames: int = 120,
    width: int = 640,
    height: int = 480,
    profile: str = "generic",
    objects: int = 1,
) -> None:
    if objects < 1:
        raise ValueError(f"objects must be >= 1, got {objects}")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    for frame_number in range(frames):
        image = np.full((height, width, 3), 40, dtype=np.uint8)
        # Doorway line at x=320.
        cv2.line(image, (320, 0), (320, height), (200, 200, 200), 2)
        if profile == "exit":
            for index in range(objects):
                if frame_number > 10 + index * 8:
                    x = int(520 - (frame_number - 10 - index * 8) * 3)
                    y = 150 + index * 45
                    cv2.rectangle(image, (x, y), (x + 40, y + 120), (0, 0, 180), -1)
                    cv2.circle(image, (x + 20, y - 15), 18, (0, 0, 180), -1)
        elif profile == "entry":
            for index in range(objects):
                x = int(80 + frame_number * 3 + index * 0)
                y = 150 + index * 45
                # Stagger starts so tracks are separable.
                if frame_number >= index * 5:
                    x = int(80 + (frame_number - index * 5) * 3)
                    cv2.rectangle(image, (x, y), (x + 40, y + 120), (0, 180, 0), -1)
                    cv2.circle(image, (x + 20, y - 15), 18, (0, 180, 0), -1)
        else:
            x = int(120 + frame_number * 3)
            y = 180
            cv2.rectangle(image, (x, y), (x + 40, y + 120), (0, 180, 0), -1)
            cv2.circle(image, (x + 20, y - 15), 18, (0, 180, 0), -1)
            if frame_number > 30:
                x2 = int(520 - (frame_number - 30) * 3)
                y2 = 220
                cv2.rectangle(image, (x2, y2), (x2 + 40, y2 + 120), (0, 0, 180), -1)
                cv2.circle(image, (x2 + 20, y2 - 15), 18, (0, 0, 180), -1)
        writer.write(image)
    writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/videos/synthetic-doorway.mp4")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--profile", choices=("entry", "exit", "generic"), default="generic")
    parser.add_argument("--objects", type=int, default=1)
    args = parser.parse_args()
    generate(
        Path(args.output),
        frames=args.frames,
        width=args.width,
        height=args.height,
        profile=args.profile,
        objects=args.objects,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
