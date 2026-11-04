#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-plan}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$ACTION" == "help" || "$ACTION" == "--help" || "$ACTION" == "-h" ]]; then
  exec "${STACK_PYTHON:-python3}" "$SCRIPT_DIR/compliance_stack.py" --help
fi
if [[ "$ACTION" == "attach" ]]; then
  echo "This launcher uses persistent logs, not tmux. Use logs/status." >&2
  exit 2
fi
exec "${STACK_PYTHON:-python3}" "$SCRIPT_DIR/compliance_stack.py" "$ACTION" --profile picture "$@"
