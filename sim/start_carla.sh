#!/usr/bin/env bash
set -euo pipefail

CARLA_ROOT="${CARLA_ROOT:-$HOME/CARLA_1.0}"
LAUNCHER="$CARLA_ROOT/CarlaUnreal.sh"

if [[ ! -x "$LAUNCHER" ]]; then
  printf 'CARLA launcher not executable: %s\n' "$LAUNCHER" >&2
  exit 1
fi

exec "$LAUNCHER" -opengl -nosound -RenderOffScreen -benchmark -fps=20 -quality-level=Epic
