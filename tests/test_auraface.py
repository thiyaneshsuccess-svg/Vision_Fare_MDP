import sys

import pytest

from visionfare.identity.auraface import AuraFaceEmbedder
from visionfare.identity.face_embedder import FaceEmbedderError


def test_a_missing_runtime_names_the_uniface_install(monkeypatch):
    # The runtime is absent: importing it must fail with the install message,
    # not with a crash inside this code.
    monkeypatch.setitem(sys.modules, "uniface", None)
    monkeypatch.setitem(sys.modules, "uniface.detection", None)
    monkeypatch.setitem(sys.modules, "uniface.recognition", None)
    with pytest.raises(FaceEmbedderError, match=r"uniface\[cpu\]"):
        AuraFaceEmbedder()


def test_a_cache_path_that_is_a_file_is_refused(tmp_path):
    cache = tmp_path / "weights"
    cache.write_bytes(b"a file, not a cache directory")
    with pytest.raises(FaceEmbedderError, match="is a file"):
        AuraFaceEmbedder(cache)


def test_constructing_the_embedder_downloads_nothing():
    # Construction only imports the runtime; the ~250 MB weights are fetched
    # on the first face that is embedded, never here.
    embedder = AuraFaceEmbedder()
    assert embedder._analyzer is None
    assert embedder._spoofer is None


def test_a_cache_directory_that_does_not_exist_yet_is_accepted(tmp_path):
    # It is a cache: UniFace creates it and downloads into it on first use.
    cache = tmp_path / "not-yet-created"
    assert AuraFaceEmbedder(cache)._cache_dir == cache
