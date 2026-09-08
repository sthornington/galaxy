#!/usr/bin/env bash
set -euo pipefail

viewer_project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
viewer_output_dir="$viewer_project_dir/crates/sim-server/static/viewer"

wasm-pack build "$viewer_project_dir/crates/sim-viewer" \
  --target web \
  --out-dir "$viewer_output_dir" \
  --release -- --locked
