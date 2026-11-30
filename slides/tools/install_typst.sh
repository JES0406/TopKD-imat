#!/usr/bin/env bash
# Install the Typst version the slides are built with (Linux x86_64) into ~/.local/bin.
# Touying, CeTZ and their dependencies download themselves on the first compile.
set -euo pipefail
VERSION=0.15.1
if command -v typst >/dev/null && typst --version | grep -q "$VERSION"; then
  typst --version; exit 0
fi
TMP="$(mktemp -d)"
cd "$TMP"
HOST="https://github.com"
curl -sSLO "$HOST/typst/typst/releases/download/v$VERSION/typst-x86_64-unknown-linux-musl.tar.xz"
tar xf typst-x86_64-unknown-linux-musl.tar.xz
mkdir -p "$HOME/.local/bin"
install -m755 typst-x86_64-unknown-linux-musl/typst "$HOME/.local/bin/typst"
rm -rf "$TMP"
typst --version
