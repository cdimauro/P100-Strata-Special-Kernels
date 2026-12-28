#!/usr/bin/env bash
# Plug-and-play patcher for users who already have Strata-nemochonk and/or Strata-qwen4
# checked out from P100-Strata-Special-Kernels (or matching upstream commits).
#
# Usage:
#   ./apply-dec29-optimizations.sh --nemochonk /path/to/Strata-nemochonk [--qwen4 /path/to/Strata-qwen4]
set -euo pipefail

NC_DIR=""
Q4_DIR=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nemochonk) NC_DIR="$2"; shift 2 ;;
    --qwen4)     Q4_DIR="$2"; shift 2 ;;
    --check)     DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$NC_DIR" && -z "$Q4_DIR" ]]; then
  echo "Pass at least one of --nemochonk DIR or --qwen4 DIR" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="$SCRIPT_DIR/../patches"

apply_one() {
  local name="$1"
  local dir="$2"
  local inc_patch="$3"
  local full_patch="$4"

  if [[ ! -d "$dir" ]]; then
    echo "ERROR: $name directory not found: $dir" >&2
    exit 1
  fi
  echo "[$name] Checking incremental patch in $dir ..."
  if (cd "$dir" && git apply --check "$inc_patch" 2>/dev/null); then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[$name] OK (dry-run): incremental patch applies cleanly."
    else
      (cd "$dir" && git apply "$inc_patch")
      echo "[$name] Applied incremental Dec29 patch cleanly!"
    fi
  elif (cd "$dir" && git apply --check "$full_patch" 2>/dev/null); then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[$name] OK (dry-run): full patch applies cleanly."
    else
      (cd "$dir" && git apply "$full_patch")
      echo "[$name] Applied full Dec29 patch cleanly!"
    fi
  else
    echo "[$name] Patch did not apply cleanly against your checkout." >&2
    echo "[$name] Recommended: copy the standalone files from 'Kernel optimizations/src/$name/' or build directly from 'Dec29 Update/engine/$name/'." >&2
    exit 1
  fi
}

if [[ -n "$NC_DIR" ]]; then
  apply_one "nemochonk" "$NC_DIR" \
    "$PATCH_DIR/nemochonk-dec29-incremental.patch" \
    "$PATCH_DIR/nemochonk-dec29-full.patch"
fi

if [[ -n "$Q4_DIR" ]]; then
  apply_one "qwen4" "$Q4_DIR" \
    "$PATCH_DIR/qwen4-dec29-incremental.patch" \
    "$PATCH_DIR/qwen4-dec29-full.patch"
fi
