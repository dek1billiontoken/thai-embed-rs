#!/usr/bin/env sh
set -eu

REPO="dek1billiontoken/thai-embed-rs"
INSTALL_DIR="${THAI_EMBED_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

ASSET=""
case "$OS-$ARCH" in
  Linux-x86_64)  ASSET="thai-embed-linux-x86_64.tar.gz" ;;
  Darwin-arm64)  ASSET="thai-embed-macos-arm64.tar.gz" ;;
  *)             ASSET="" ;;
esac

mkdir -p "$INSTALL_DIR"

if [ -n "$ASSET" ]; then
  URL="https://github.com/$REPO/releases/latest/download/$ASSET"
  echo "Downloading $URL ..."
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  if curl -fsSL "$URL" -o "$TMP_DIR/$ASSET"; then
    tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR"
    mv "$TMP_DIR/thai-embed" "$INSTALL_DIR/thai-embed"
    chmod +x "$INSTALL_DIR/thai-embed"
    echo "Installed thai-embed to $INSTALL_DIR/thai-embed"
    echo "Make sure $INSTALL_DIR is in your PATH."
    exit 0
  fi
fi

if command -v cargo >/dev/null 2>&1; then
  echo "Building from source via cargo install..."
  cargo install --git "https://github.com/$REPO" thai-embed-cli
else
  echo "Prebuilt binary not available for $OS-$ARCH and cargo was not found." >&2
  echo "Install Rust from https://rustup.rs and run:" >&2
  echo "  cargo install --git https://github.com/$REPO thai-embed-cli" >&2
  exit 1
fi
