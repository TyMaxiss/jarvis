#!/usr/bin/env bash
# Run after the release build. The private key and password never enter the Gradle project.
set -euo pipefail

: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK directory}"
: "${JARVIS_ANDROID_KEYSTORE:?Set JARVIS_ANDROID_KEYSTORE to your private .p12 file}"
: "${JARVIS_ANDROID_PASSWORD_FILE:?Set JARVIS_ANDROID_PASSWORD_FILE to the password file}"

tools="$ANDROID_HOME/build-tools/35.0.0"
base="$(cd "$(dirname "$0")" && pwd)"
version="$(sed -nE 's/^__version__ = "([0-9]+\.[0-9]+\.[0-9]+)"$/\1/p' "$base/../assistant/__init__.py")"
[[ -n "$version" ]] || { echo "Expected a stable version" >&2; exit 1; }
input="$base/app/build/outputs/apk/release/app-release-unsigned.apk"
dir="$base/build/release"
mkdir -p "$dir"
name="Jarvis-Android-$version.apk"
"$tools/aapt" dump badging "$input" | grep -F "package: name='ru.tymaxiss.jarvis'" | grep -F "versionName='$version'"
"$tools/zipalign" -c -P 16 4 "$input"
"$tools/apksigner" sign --ks "$JARVIS_ANDROID_KEYSTORE" --ks-key-alias jarvis \
    --ks-pass "file:$JARVIS_ANDROID_PASSWORD_FILE" --v4-signing-enabled false \
    --out "$dir/$name" "$input"
"$tools/apksigner" verify --verbose --print-certs "$dir/$name"
(cd "$dir" && sha256sum "$name" > "$name.sha256" && cat "$name.sha256")
