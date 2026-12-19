#!/bin/sh
# Builds the static site into dist/ (what GitHub Pages serves) and the CLI.
#   ./build.sh            full build (wasm + TS bundle + sample replay)
#   ./build.sh --no-sample  skip generating the bundled sample replay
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
"$CARGO" build --release -p agarium-cli

rm -rf dist && mkdir -p dist
cp web/index.html web/style.css web/favicon.svg dist/
cp target/wasm32-unknown-unknown/release/agarium_web.wasm dist/agarium.wasm
bun build ./web/src/main.ts --outdir ./dist --target browser --sourcemap=linked

if [ "$1" != "--no-sample" ]; then
  ./target/release/agarium run --minutes 4 --seed 7 --out dist/sample.agarium > /dev/null
fi
ls -la dist
