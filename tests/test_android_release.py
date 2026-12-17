"""Check staging without a signing key, network or Android SDK."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from android.release import compact, restore


def test_signed_layout_preserved_from_reordered_unsigned_apk(tmp_path: Path) -> None:
    unsigned = tmp_path / "build.apk"
    signed = tmp_path / "signed.apk"
    model = b"voice" * 150_000
    library = b"library" * 100_000
    with zipfile.ZipFile(unsigned, "w") as archive:
        archive.writestr("lib/engine.so", library)
        archive.writestr("assets/model.onnx", model)
        archive.writestr("small", b"app")
    with zipfile.ZipFile(signed, "w") as archive:
        archive.writestr("META-INF/MANIFEST.MF", b"signature")
        archive.writestr("assets/model.onnx", model)
        archive.writestr("small", b"app")
        archive.writestr("lib/engine.so", library)
        archive.comment = b"preserve signed trailer"
    apk = signed.read_bytes()
    pieces, reuse = compact(signed, apk)
    assert len(pieces) < 1024
    assert restore(unsigned, pieces, reuse) == apk
    with pytest.raises(ValueError, match="offset"):
        restore(unsigned, pieces, [(len(pieces) + 1, "assets/model.onnx")])
    # CI must use the bodies it built. An altered model will fail the signed APK checksum.
    with zipfile.ZipFile(unsigned, "w") as archive:
        archive.writestr("lib/engine.so", library)
        archive.writestr("assets/model.onnx", model + b"!")
    assert restore(unsigned, pieces, reuse) != apk
