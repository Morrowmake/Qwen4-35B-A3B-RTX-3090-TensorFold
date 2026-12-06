#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Download the Qwen4-35B-A3B FITQ 3.20 bpw checkpoint into MODEL_DIR, or with
# `drafter` the shared DFlash2 8.00 bpw (plain8) drafter into DRAFTER_DIR.
# Pure curl, resumable (-C -); SHA-256 is verified by scripts/prepare.sh.
# Usage: scripts/fetch.sh [DIR]  |  scripts/fetch.sh drafter [DIR]   (HF_TOKEN sent when set)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

if [[ "${1:-}" == drafter ]]; then
  DIR="${2:-$DRAFTER_DIR}"
  REPO="$DRAFTER_REPO"
  REV="$DRAFTER_REV"
  FILES=(config.json README.md "$DRAFTER_FILE")
  LINK_NAME=drafter.fitq
  LINK_TARGET="$DRAFTER_FILE"
else
  DIR="${1:-$MODEL_DIR}"
  REPO="$MODEL_REPO"
  REV="$HF_REVISION"
  FILES=(config.json generation_config.json tokenizer_config.json tiktoken.model
         tokenization_qwen4.py encoding_qwen4.py processing_qwen4.py
         processor_config.json preprocessor_config.json video_preprocessor_config.json
         qwen4_detector.py fitq_stats.json LICENSE README.md "$MODEL_FILE")
  LINK_NAME=model.fitq
  LINK_TARGET="$MODEL_FILE"
fi

AUTH=()
[[ -n "${HF_TOKEN:-}" ]] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
mkdir -p "$DIR"
for f in "${FILES[@]}"; do
  mkdir -p "$DIR/$(dirname "$f")"
  log "fetching $f"
  curl -fL --retry 5 --retry-delay 5 -C - "${AUTH[@]}" -o "$DIR/$f" \
    "https://huggingface.co/$REPO/resolve/$REV/$f" \
    || die "could not fetch $f from $REPO@${REV:0:12}"
done
[[ "$LINK_TARGET" == "$LINK_NAME" ]] || ln -sfn "$LINK_TARGET" "$DIR/$LINK_NAME"
log "$REPO@${REV:0:12} is in $DIR"
