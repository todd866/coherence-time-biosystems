#!/usr/bin/env bash
# Deterministically regenerates every JSON result file for biosystems/4_coherence_time.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
BIN=target/release/coherence_time_sim
THREADS="${THREADS:-6}"
for assay in analytical fig1 fig2 supplementary; do
  echo "== $assay $(date -u +%H:%M:%SZ)"
  "$BIN" "$assay" threads="$THREADS" out=../results
done
echo "== done $(date -u +%H:%M:%SZ)"
