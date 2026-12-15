#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

COMPOSE_FILE="docker-compose.dgx.yml"
PW_LOG="data/control_password.log"

show_password() {
  if [[ -f "$PW_LOG" ]]; then
    echo "--- Active Temporary Password ($PW_LOG) ---"
    cat "$PW_LOG"
  else
    echo "--- Checking container logs for temporary password ---"
    docker compose -f "$COMPOSE_FILE" logs --no-color | grep -E "Temporary Control Studio password|CONTROL_PASSWORD=" | tail -n 5 || true
  fi
}

print_urls() {
  local port="${PORT:-8000}"
  local ip
  ip="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
  ip="${ip:-localhost}"
  echo "========================================================================"
  echo "  RoboTracki v2 (DGX Spark) is running"
  echo "  Video Wall (OBS) : http://${ip}:${port}/wall"
  echo "  Control Studio   : http://${ip}:${port}/studio"
  echo "========================================================================"
  show_password
}

usage() {
  cat <<EOF
Usage: ./dgx.sh <command>

Commands:
  up          Build and start the DGX Spark container in background
  start       Start an existing stopped container
  stop        Stop the running container (keeps state/volumes)
  restart     Restart the container
  down        Stop and remove the container
  status      Show container status
  logs        Follow container logs (Ctrl+C to exit)
  password    Print the generated Control Studio password
  export-trt  Compile models/best.pt -> models/best.engine (TensorRT FP16)
EOF
}

cmd="${1:-help}"
case "$cmd" in
  up)
    mkdir -p models videos recordings data
    docker compose -f "$COMPOSE_FILE" up -d --build
    sleep 3
    print_urls
    ;;
  start)
    docker compose -f "$COMPOSE_FILE" start
    sleep 2
    print_urls
    ;;
  stop)
    docker compose -f "$COMPOSE_FILE" stop
    ;;
  restart)
    docker compose -f "$COMPOSE_FILE" restart
    sleep 2
    print_urls
    ;;
  down)
    docker compose -f "$COMPOSE_FILE" down
    ;;
  status)
    docker compose -f "$COMPOSE_FILE" ps
    ;;
  logs)
    docker compose -f "$COMPOSE_FILE" logs -f
    ;;
  password)
    show_password
    ;;
  export-trt)
    docker compose -f "$COMPOSE_FILE" exec robotracki python3 run.py --export-trt
    ;;
  *)
    usage
    exit 1
    ;;
esac
