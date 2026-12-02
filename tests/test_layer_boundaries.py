from pathlib import Path

import visionfare.contracts
from visionfare.crossing import geometry

FORBIDDEN_TOKENS = ("ultralytics", "deep_sort", "deep_sort_realtime", "torch", "cv2")


def _source(module: object) -> str:
    file = getattr(module, "__file__", None)
    assert file is not None, f"{module!r} has no source file"
    return Path(file).read_text(encoding="utf-8")


def test_contracts_and_crossing_geometry_do_not_import_the_vision_stack():
    for module in (visionfare.contracts, geometry):
        source = _source(module)
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{module.__name__} must not reference {token!r}"
