#!/bin/sh
# Builds the static site into dist/ (what GitHub Pages serves).
set -e
cd "$(dirname "$0")"

# Use the rustup toolchain explicitly: a Homebrew rustc earlier in PATH has no wasm target.
if command -v rustup >/dev/null 2>&1; then
  TC="$(rustup run stable rustc --print sysroot)/bin"
  export RUSTC="$TC/rustc" RUSTDOC="$TC/rustdoc"
  CARGO="$TC/cargo"
else
  CARGO=cargo
fi

"$CARGO" build --release -p agarium-web --target wasm32-unknown-unknown

rm -rf dist && mkdir -p dist
# Every file is loaded as "?v=<build>": a deploy never mixes a fresh page with
# a cached worker or wasm from the previous one (Pages caches for 10 minutes).
BUILD="$(git rev-parse --short HEAD 2>/dev/null || echo dev)-$(date +%s)"
sed -e "s/href=\"style.css\"/href=\"style.css?v=$BUILD\"/" -e "s/src=\"main.js\"/src=\"main.js?v=$BUILD\"/" web/index.html > dist/index.html
cp web/style.css web/favicon.svg dist/
cp target/wasm32-unknown-unknown/release/agarium_web.wasm dist/agarium.wasm
# The page and the simulation worker (one copy of the wasm per CPU core).
bun build ./web/src/main.ts ./web/src/worker.ts --outdir ./dist --target browser --sourcemap=linked --define "BUILD_ID=\"$BUILD\""
ls -la dist
