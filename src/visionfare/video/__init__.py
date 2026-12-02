"""Video input: frame iteration and metadata for a local file or camera index."""

from .reader import Frame, VideoMetadata, VideoReader, VideoSourceError

__all__ = ["Frame", "VideoMetadata", "VideoReader", "VideoSourceError"]
