#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
revision="$(git rev-parse --short=12 HEAD)"
source_fingerprint() {
    git ls-files -z --cached --others --exclude-standard |
        LC_ALL=C sort -z |
        while IFS= read -r -d '' release_source_path; do
            if [[ -f "$release_source_path" ]]; then
                sha256sum -- "$release_source_path"
            fi
        done |
        sha256sum |
        cut -d ' ' -f 1
}
release_source_hash="$(source_fingerprint)"
if [[ -n "$(git status --porcelain)" ]]; then
    revision="${revision}-dirty-${release_source_hash:0:12}"
fi
export SIM_BUILD_REVISION="$revision"
release_root="${SIM_RELEASE_ROOT:-$project_dir/output/releases}"
mkdir -p "$release_root"
staging_dir="$(mktemp -d "$release_root/.build.XXXXXXXX")"
printf 'Building release in %s (failed builds are retained for diagnosis)\n' "$staging_dir"

cargo build --locked --release -p sim-server
./scripts/build-viewer.sh
if [[ "$(source_fingerprint)" != "$release_source_hash" ]]; then
    printf 'Source changed during the build; retained staging directory: %s\n' "$staging_dir" >&2
    exit 1
fi
install -m 755 target/release/sim-server "$staging_dir/sim-server"
install -m 755 scripts/supervise-release.py "$staging_dir/supervise-release.py"
cp -a crates/sim-server/static "$staging_dir/static"
printf '%s\n' "$revision" > "$staging_dir/BUILD_REVISION"
printf '%s\n' "$release_source_hash" > "$staging_dir/SOURCE_SHA256"
release_dir="$release_root/$(date -u +%Y%m%dT%H%M%SZ)-$revision"
if [[ -e "$release_dir" ]]; then
    printf 'Release already exists: %s\n' "$release_dir" >&2
    exit 1
fi
mv "$staging_dir" "$release_dir"
printf 'Release ready: %s\n' "$release_dir"
printf 'Launch with SIM_STATIC_DIR=%q/static %q/sim-server\n' "$release_dir" "$release_dir"
