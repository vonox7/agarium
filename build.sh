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
cp web/index.html web/style.css web/favicon.svg dist/
cp target/wasm32-unknown-unknown/release/agarium_web.wasm dist/agarium.wasm
# The page and the simulation worker (one copy of the wasm per CPU core).
bun build ./web/src/main.ts ./web/src/worker.ts --outdir ./dist --target browser --sourcemap=linked
ls -la dist
