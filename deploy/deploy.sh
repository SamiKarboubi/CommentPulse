#!/usr/bin/env bash
# Runs ON the EC2 instance (sent by the GitHub Actions deploy workflow through SSM).
#
# 1. pulls the new image from ECR,
# 2. renders the runtime secrets from SSM Parameter Store into a root-only env file,
# 3. swaps the container and rolls back if the new one never becomes healthy.
#
# Inputs: IMAGE, AWS_REGION. Optional: SSM_PARAMETER_PATH, HOST_PORT.
set -euo pipefail

: "${IMAGE:?IMAGE is required}"
: "${AWS_REGION:?AWS_REGION is required}"
SSM_PARAMETER_PATH="${SSM_PARAMETER_PATH:-/commentpulse/api/}"
HOST_PORT="${HOST_PORT:-5000}"
CONTAINER=commentpulse-api
ENV_DIR=/etc/commentpulse
ENV_FILE="$ENV_DIR/api.env"
REGISTRY="${IMAGE%%/*}"

log() { echo "[deploy] $*"; }

log "Logging in to $REGISTRY"
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null

log "Pulling $IMAGE"
docker pull --quiet "$IMAGE"

log "Rendering secrets from SSM Parameter Store ($SSM_PARAMETER_PATH)"
install -d -m 700 "$ENV_DIR"
umask 077
aws ssm get-parameters-by-path \
  --region "$AWS_REGION" \
  --path "$SSM_PARAMETER_PATH" \
  --with-decryption \
  --query 'Parameters[*].[Name,Value]' \
  --output text \
  | while IFS=$'\t' read -r name value; do printf '%s=%s\n' "${name##*/}" "$value"; done \
  > "$ENV_FILE.new"
mv "$ENV_FILE.new" "$ENV_FILE"

previous_image=$(docker inspect --format '{{.Config.Image}}' "$CONTAINER" 2>/dev/null || true)

run_container() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d \
    --name "$CONTAINER" \
    --restart unless-stopped \
    --env-file "$ENV_FILE" \
    -e TRUST_PROXY=true \
    -p "${HOST_PORT}:5000" \
    --read-only --tmpfs /tmp \
    --cap-drop ALL --security-opt no-new-privileges \
    --log-opt max-size=10m --log-opt max-file=3 \
    "$1" >/dev/null
}

wait_healthy() {
  for _ in $(seq 1 30); do
    status=$(docker inspect --format '{{.State.Health.Status}}' "$CONTAINER" 2>/dev/null || echo missing)
    [ "$status" = "healthy" ] && return 0
    [ "$status" = "unhealthy" ] && return 1
    sleep 5
  done
  return 1
}

log "Starting $IMAGE"
run_container "$IMAGE"

if wait_healthy; then
  log "Deployment healthy"
  docker image prune -af --filter "until=168h" >/dev/null || true
  exit 0
fi

log "New container is not healthy. Last logs:"
docker logs --tail 50 "$CONTAINER" || true
if [ -n "$previous_image" ]; then
  log "Rolling back to $previous_image"
  run_container "$previous_image"
fi
exit 1
