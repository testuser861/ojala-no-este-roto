#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v node >/dev/null 2>&1; then
  echo "[ERROR] Instala Node.js LTS desde https://nodejs.org/"
  exit 1
fi
exec node ./iniciar-local.mjs
