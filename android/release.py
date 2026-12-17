"""Stage a signed APK in GitHub or verify it against the unsigned CI build. No key is required."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
PLAN = BASE / "release.json"
CERTIFICATE = "3b195ad230d5cb538df72648257f55ab510649d3321cd50246ab00db86c599f1"


def github(*args: str, data: bytes | None = None) -> dict:
    return json.loads(subprocess.check_output(["gh", *args], input=data))


def files(apk: Path) -> dict[str, bytes]:
    """APK v1 adds three signature files. v2/v3 live outside the ZIP entries."""
    with zipfile.ZipFile(apk) as archive:
        entries = archive.infolist()
        if len({item.filename for item in entries}) != len(entries):
            raise ValueError(f"Duplicate APK entries: {apk}")
        return {
            item.filename: hashlib.sha256(archive.read(item)).digest()
            for item in entries
            if item.filename not in {"META-INF/MANIFEST.MF", "META-INF/JARVIS.SF", "META-INF/JARVIS.RSA"}
        }


def verify(apk: Path, unsigned: Path) -> None:
    tools = Path(os.environ["ANDROID_HOME"]) / "build-tools"
    signer = tools / "35.0.0" / "apksigner"
    if not signer.exists():
        signer = sorted(tools.glob("*/apksigner"))[-1]
    result = subprocess.check_output([signer, "verify", "--print-certs", apk], text=True)
    digests = re.findall(r"certificate SHA-256 digest: ([0-9a-f]{64})", result)
    if digests != [CERTIFICATE]:
        raise ValueError("Unexpected Android signing certificate")
    first, second = files(apk), files(unsigned)
    if first != second:
        mismatch = [key for key in first.keys() | second.keys() if first.get(key) != second.get(key)]
        raise ValueError(f"Signed APK differs from the build: {sorted(mismatch)}")
    print(f"Verified signature and {len(first)} APK entries against the unsigned build")


def main(action: str, version: str) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Expected a stable version")
    repo = os.environ["GH_REPO"]
    name = f"Jarvis-Android-{version}.apk"
    draft = github("release", "view", "v" + version, "--json", "apiUrl,isDraft,targetCommitish")
    if not draft["isDraft"]:
        raise ValueError("Expected an unpublished release")
    if action == "stage":
        apk = BASE / "build" / "release" / name
        verify(apk, BASE / "app/build/outputs/apk/release/app-release-unsigned.apk")
        data = apk.read_bytes()
        payload = {"content": base64.b64encode(data).decode("ascii"), "encoding": "base64"}
        # A Git blob stages public APK bytes for this release only. No binary in the source tree.
        blob = github("api", f"repos/{repo}/git/blobs", "--input", "-", data=json.dumps(payload).encode())
        plan = dict(
            version=version, draft=draft["apiUrl"], blob=blob["sha"], sha256=hashlib.sha256(data).hexdigest()
        )
        PLAN.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    elif action == "verify":
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        if plan["version"] != version or plan["draft"] != draft["apiUrl"]:
            raise ValueError("Draft or version mismatch")
        if not re.fullmatch(r"[a-f0-9]{40}", plan["blob"]):
            raise ValueError("Invalid blob id")
        blob = github("api", f"repos/{repo}/git/blobs/{plan['blob']}")
        data = base64.b64decode(blob["content"])
        if hashlib.sha256(data).hexdigest() != plan["sha256"]:
            raise ValueError("Invalid APK checksum")
        apk = Path("release") / name
        apk.write_bytes(data)
        verify(apk, Path("artifacts/Jarvis-Android/app-release-unsigned.apk"))
    else:
        raise ValueError("Expected stage or verify")


if __name__ == "__main__":
    main(*sys.argv[1:])
