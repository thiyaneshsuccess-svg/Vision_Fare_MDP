"""Face identity for the fare flow: sessions, matching and settlement."""

from .face_embedder import (
    DEFAULT_FACE_MARGIN,
    FaceEmbedder,
    FaceEmbedderError,
    build_face_embedder,
    face_crop_box,
)
from .matcher import (
    AMBIGUOUS_MATCH,
    BELOW_THRESHOLD,
    MATCHED,
    NO_OPEN_SESSION,
    FaceMatcher,
    MatchResult,
    cosine_similarity,
    validate_embedding,
)
from .sessions import (
    JourneySession,
    JourneySessionStore,
    SessionStoreError,
)
from .settlement import (
    CHARGED,
    NO_FACE,
    NO_SESSION,
    NOT_CHARGED,
    SESSION_OPENED,
    JourneyBilling,
    Settlement,
)

__all__ = [
    "AMBIGUOUS_MATCH",
    "BELOW_THRESHOLD",
    "CHARGED",
    "DEFAULT_FACE_MARGIN",
    "FaceEmbedder",
    "FaceEmbedderError",
    "FaceMatcher",
    "JourneyBilling",
    "JourneySession",
    "JourneySessionStore",
    "MATCHED",
    "MatchResult",
    "NO_FACE",
    "NO_OPEN_SESSION",
    "NO_SESSION",
    "NOT_CHARGED",
    "SESSION_OPENED",
    "SessionStoreError",
    "Settlement",
    "build_face_embedder",
    "cosine_similarity",
    "face_crop_box",
    "validate_embedding",
]
