"""AuraFace through UniFace: the face model this build is wired to.

AuraFace v1 (fal.ai) is an Apache-2.0, ResNet100 / ArcFace-style face
recognition network that returns a 512-dimensional identity vector. UniFace
loads it on ONNX Runtime with no compiler, supplies face detection (SCRFD)
and the 5-point alignment, and returns a normalised embedding per face:

    analyzer = FaceAnalyzer(detector=SCRFD(), recognizer=AuraFace())
    for face in analyzer.analyze(image):  # bbox, confidence, embedding
        ...

No weights are downloaded by this code: UniFace fetches them on first use,
verifies them against a SHA-256 checksum and caches them in
``~/.uniface/models`` or in ``UNIFACE_CACHE_DIR``. ``identity.model_path``
sets that cache directory, so a deployment can keep the weights on its own
disk; an absent ``model_path`` uses UniFace's default cache.

Loading is lazy: construction only imports the runtime and records the cache
directory, so a missing package is reported before a run starts, while the
~250 MB download happens on the first face that is actually embedded.

A missing runtime, a cache path that is a file, a load/download failure and
a vector that is not 512 dimensions are refused instead of substituted: a
similarity between two different models' vectors means nothing, and every
wrong match moves money.

This module makes no accuracy claim. Published AuraFace operating points (a
threshold near 0.3-0.45, with impostor similarities up to about 0.4 on
other galleries) are a starting point for ``identity.match_threshold`` on
this footage, not a calibration.
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path
from typing import Any

from ..config import IdentityConfig
from ..contracts import BBox
from ..video.reader import Frame
from .face_embedder import FaceEmbedderError, face_crop_box
from .liveness import LivenessError, LivenessResult
from .matcher import validate_embedding

MODEL_NAME = "auraface"
EMBEDDING_SIZE = 512


class AuraFaceEmbedder:
    """AuraFace over UniFace: detect, align and embed the face in a box."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        cache_dir: Path | None = None
        if model_path is not None:
            if not isinstance(model_path, (str, Path)):
                raise FaceEmbedderError(
                    "identity.model_path must be a directory path or unset, "
                    f"got {type(model_path).__name__}"
                )
            cache_dir = Path(model_path)
            if cache_dir.exists() and not cache_dir.is_dir():
                raise FaceEmbedderError(
                    f"identity.model_path {str(cache_dir)!r} is a file, but it "
                    "must be a directory: it is where UniFace caches and "
                    "verifies the AuraFace weights"
                )
        self._cache_dir = cache_dir
        self._require_runtime(cache_dir)
        self._analyzer: Any | None = None
        self._spoofer: Any | None = None

    @staticmethod
    def _require_runtime(cache_dir: Path | None) -> None:
        """Import UniFace now and point its cache at ``model_path``, or refuse.

        Importing here (not on the first face) reports a missing install before
        a run starts, and still downloads nothing.
        """
        try:
            from uniface.detection import SCRFD  # noqa: F401
            from uniface.recognition import AuraFace  # noqa: F401
            from uniface.spoofing import MiniFASNet  # noqa: F401
            from uniface.model_store import set_cache_dir
        except ImportError as exc:
            raise FaceEmbedderError(
                "AuraFace needs the uniface package with an ONNX Runtime "
                "extra. Install it (pip install \"uniface[cpu]\") before "
                "enabling identity, or set identity.enabled: false."
            ) from exc
        if cache_dir is not None:
            set_cache_dir(str(cache_dir))

    def _load(self) -> Any:
        """Build the analyzer once; the weights download on this first call."""
        if self._analyzer is not None:
            return self._analyzer
        from uniface.analyzer import FaceAnalyzer
        from uniface.detection import SCRFD
        from uniface.recognition import AuraFace

        where = (
            f" into {str(self._cache_dir)!r}"
            if self._cache_dir is not None
            else ""
        )
        try:
            analyzer = FaceAnalyzer(
                detector=SCRFD(), recognizer=AuraFace()
            )
        except Exception as exc:
            # A download, checksum or ONNX Runtime failure all arrive here
            # as different types; report all of them as one refusal.
            raise FaceEmbedderError(
                f"cannot load AuraFace through UniFace{where}: {exc}"
            ) from exc
        self._analyzer = analyzer
        return analyzer

    def embed(self, frame: Frame, bbox: BBox) -> tuple[float, ...] | None:
        """The unit-length AuraFace embedding of the face in ``bbox``."""
        try:
            crop = face_crop_box(
                bbox, width=frame.width, height=frame.height
            )
        except ValueError:
            return None
        left, top, right, bottom = crop
        if right <= left or bottom <= top:
            return None
        image = frame.image[top:bottom, left:right]
        if image.size == 0:
            return None

        faces = self._load().analyze(image)
        if not faces:
            return None
        best = max(faces, key=lambda face: float(face.confidence))
        vector = getattr(best, "embedding", None)
        if vector is None:
            return None
        values = validate_embedding(
            [float(value) for value in vector], name="AuraFace embedding"
        )
        if len(values) != EMBEDDING_SIZE:
            raise FaceEmbedderError(
                f"the AuraFace recognizer returned a {len(values)}-d vector, "
                f"but this build expects {EMBEDDING_SIZE}; check that the "
                "recognizer is AuraFace v1 and not another model"
            )
        norm = sqrt(sum(value * value for value in values))
        if norm == 0.0:
            return None
        return tuple(value / norm for value in values)

    def liveness(
        self, frame: Frame, bbox: BBox, *, minimum_score: float
    ) -> LivenessResult:
        """Score the face in ``bbox`` as a live person or a presentation."""
        try:
            crop = face_crop_box(
                bbox, width=frame.width, height=frame.height
            )
        except ValueError:
            return LivenessResult(minimum_score=minimum_score)
        left, top, right, bottom = crop
        if right <= left or bottom <= top:
            return LivenessResult(minimum_score=minimum_score)
        image = frame.image[top:bottom, left:right]
        if image.size == 0:
            return LivenessResult(minimum_score=minimum_score)

        faces = self._load().analyze(image)
        if not faces:
            return LivenessResult(minimum_score=minimum_score)
        best = max(faces, key=lambda face: float(face.confidence))
        x1, y1, x2, y2 = (float(value) for value in best.bbox)
        result = self._load_spoofer().predict(
            image,
            [x1 + left, y1 + top, x2 + left, y2 + top],
        )
        # MiniFASNet reports only the chosen class's probability, so a
        # "fake" prediction is a 0.0 live score, not a per-class guess.
        score = float(result.confidence) if result.is_real else 0.0
        return LivenessResult(minimum_score=minimum_score, score=score)

    def _load_spoofer(self) -> Any:
        """Build MiniFASNet once; its small weights download here."""
        if self._spoofer is not None:
            return self._spoofer
        from uniface.spoofing import MiniFASNet

        try:
            spoofer = MiniFASNet()
        except Exception as exc:
            raise LivenessError(
                "cannot load UniFace's MiniFASNet anti-spoofing model: "
                f"{exc}"
            ) from exc
        self._spoofer = spoofer
        return spoofer


__all__ = ["AuraFaceEmbedder", "EMBEDDING_SIZE", "MODEL_NAME"]
