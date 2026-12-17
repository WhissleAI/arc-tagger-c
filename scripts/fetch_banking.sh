#!/usr/bin/env bash
# Download the banking model and unlock it with your key, into ./models/banking (or $1).
#   scripts/fetch_banking.sh [DEST_DIR]
# The file is public and encrypted (AES-256); the key comes from Whissle. It is read from, in this order:
#   ARCTAG_KEY        the key itself
#   ARCTAG_KEY_FILE   a file that holds it
#   a prompt, when run in a terminal
# Env: ARCTAG_BANKING_URL  another location of the encrypted file (file:// works too)
set -euo pipefail
VERSION="0.7.0-preview"
SHA256="49bff2b6ca52fb6397c0ee69aa82e553b6b188780894e8e340485eb507b013df"
NAME="arctag-banking-$VERSION.tar.gz.enc"
URL="${ARCTAG_BANKING_URL:-https://github.com/WhissleAI/arc-tagger-c/releases/download/banking-v$VERSION/$NAME}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/models/banking}"
sha() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
command -v openssl >/dev/null || { echo "openssl is needed to unlock the model" >&2; exit 1; }

key="${ARCTAG_KEY:-}"
[ -z "$key" ] && [ -n "${ARCTAG_KEY_FILE:-}" ] && key="$(cat "$ARCTAG_KEY_FILE")"
if [ -z "$key" ] && [ -t 0 ]; then read -rsp "Banking model key: " key; echo; fi
key="$(printf %s "$key" | tr -d '[:space:]')"
[ -n "$key" ] || { echo "no key: set ARCTAG_KEY or ARCTAG_KEY_FILE (ask Whissle for one)" >&2; exit 2; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "fetching $NAME"
curl -fsSL --retry 3 -o "$tmp/model.enc" "$URL" || { echo "failed to fetch $URL" >&2; exit 1; }
[ "$(sha "$tmp/model.enc" | cut -d' ' -f1)" = "$SHA256" ] || { echo "the download is damaged or is another version" >&2; exit 1; }

# the key goes through the environment of this one command: never on a command line, where other users could see it
mkdir "$tmp/model"
ARCTAG_KEY="$key" openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -md sha256 -pass env:ARCTAG_KEY \
  -in "$tmp/model.enc" -out "$tmp/model.tgz" 2>/dev/null && tar -xzf "$tmp/model.tgz" -C "$tmp/model" 2>/dev/null \
  || { echo "this key does not open banking model $VERSION" >&2; exit 3; }
(cd "$tmp/model" && sha -c SHA256SUMS >/dev/null) || { echo "the unlocked files are damaged" >&2; exit 1; }

mkdir -p "$DEST"
mv -f "$tmp"/model/* "$DEST/"
echo "banking model $VERSION in $DEST"
