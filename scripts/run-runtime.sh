#!/usr/bin/env bash
set -euo pipefail

# Default to loopback for SSH/TLS forwarding. Direct LAN access requires an
# explicit BIND_ADDRESS, preferably the Spark's dedicated 10GbE address.
image_name="${IMAGE_NAME:-galaxy-runtime:latest}"
container_name="${CONTAINER_NAME:-galaxy-runtime}"
bind_address="${BIND_ADDRESS:-127.0.0.1}"
http_port="${HOST_HTTP_PORT:-8080}"
volume_name="${SNAPSHOT_VOLUME:-galaxy-snapshots}"

case "$bind_address" in
  127.0.0.1|::1|'[::1]') ;;
  *)
    if [[ -z "${SIM_ACCESS_TOKEN:-}" ]]; then
      printf 'Warning: non-loopback access has no authentication. Set SIM_ACCESS_TOKEN and use HTTPS/SSH or a trusted isolated network.\n' >&2
    fi
    ;;
esac

if docker container inspect "$container_name" >/dev/null 2>&1; then
  printf 'Container %s already exists. Stop/remove it explicitly or choose CONTAINER_NAME.\n' "$container_name" >&2
  exit 1
fi

exec docker run --init --device nvidia.com/gpu=all \
  --name "$container_name" --restart unless-stopped \
  --security-opt no-new-privileges --cap-drop ALL \
  --publish "${bind_address}:${http_port}:8080" \
  --mount "type=volume,source=${volume_name},target=/data/snapshots" \
  --env SIM_ACCESS_TOKEN --env SIM_ALLOWED_ORIGINS \
  --env SIM_SERVER_MAX_SESSIONS --env SIM_SERVER_MAX_PARTICLES \
  --env SIM_MAX_CHECKPOINTS --env SIM_MAX_SNAPSHOT_BYTES \
  "$image_name"
