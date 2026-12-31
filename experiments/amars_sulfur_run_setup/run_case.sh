#!/usr/bin/env bash
set -euo pipefail

launcher=$(realpath -- "${BASH_SOURCE[0]}")
checkout=$(cd -- "$(dirname -- "$launcher")/../.." && pwd)
config=$(realpath -e -- "${1:?Usage: run_case.sh CASE_CONFIG.yaml}")
python=${AMARS_PYTHON:-"$checkout/.env/bin/python"}

cd -- "$(dirname -- "$config")"
exec "$python" -u "$checkout/amars.py" "$config"
