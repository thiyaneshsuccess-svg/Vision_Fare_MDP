"""The face-embedding interface and the one model this build wires.

The identity flow needs one thing the counting stack does not have: a vector
that represents a face. This module declares that interface and the crop it is
given, and :func:`build_face_embedder` builds the configured model.

The configured model is **AuraFace** (fal/AuraFace-v1): an Apache-2.0,
ResNet100 / ArcFace-style recognition network with 512-dimensional
embeddings. It is loaded through **UniFace** in
:mod:`visionfare.identity.auraface`, which runs it on ONNX Runtime with no
compiler, supplies face detection and alignment, and downloads the weights
(SHA-256 verified) on first use. ``identity.model_path`` is that cache
directory; unset, UniFace's default cache is used.

An embedder built from an unverified descriptor would produce
confident-looking matches with unknown error rates, and every one of those
matches would move money -- which is why the model is named and pinned, and
why a missing runtime or a failed load is reported rather than substituted.

``identity.match_threshold`` and ``identity.ambiguity_margin`` are still
starting points from published measurements, not calibrated values for this
footage; measure the distance distribution here before relying on them.
"""

from __future__ import annotations

from typing import Protocol

from ..config import IdentityConfig
from ..contracts import BBox
from ..video.reader import Frame

# The padded box around a person detection that is searched for a face.
# Widened from 0.15: real doorway crops were too tight for SCRFD to find a
# face, so the search area now covers more of the head and shoulders.
DEFAULT_FACE_MARGIN = 0.4


class FaceEmbedderError(RuntimeError):
    """Raised when no usable face embedder is available."""


class FaceEmbedder(Protocol):
    """Turns one person box in one frame into a face embedding, or ``None``."""

    def embed(self, frame: Frame, bbox: BBox) -> tuple[float, ...] | None:
        ...


def face_crop_box(
    bbox: BBox, *, width: int, height: int, margin: float = DEFAULT_FACE_MARGIN
) -> tuple[int, int, int, int]:
    """The integer pixel box searched for a face: the head area of a person.

    The face search is restricted to the top of the person box (where a face
    is for both the entry and exit camera), expanded by ``margin`` and clipped
    to the frame, so the rest of the person and the background are never part
    of the embedding input.
    """
    if not 0.0 <= margin <= 1.0:
        raise ValueError(f"margin must be within [0, 1], got {margin!r}")
    x1, y1, x2, y2 = (float(value) for value in bbox)
    box_width = x2 - x1
    head_height = (y2 - y1) / 2.0
    pad_x = box_width * margin
    pad_y = head_height * margin

    left = max(0, int(round(x1 - pad_x)))
    top = max(0, int(round(y1 - pad_y)))
    right = min(width, int(round(x2 + pad_x)))
    bottom = min(height, int(round(y1 + head_height + pad_y)))
    if right <= left or bottom <= top:
        raise ValueError(
            f"the face search box for bbox {bbox!r} in {width}x{height} is empty"
        )
    return left, top, right, bottom


def build_face_embedder(config: IdentityConfig) -> FaceEmbedder:
    """Build the configured face model, or refuse with the missing piece."""
    if not config.enabled:
        raise FaceEmbedderError(
            "identity.enabled is false, so no face embedder is built"
        )
    if config.model != "auraface":
        raise FaceEmbedderError(
            f"identity.model must be 'auraface', got {config.model!r}"
        )
    # Imported here so the counting stack never imports ONNX Runtime.
    from .auraface import AuraFaceEmbedder

    return AuraFaceEmbedder(config.model_path)
