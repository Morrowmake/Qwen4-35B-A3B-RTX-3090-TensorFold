#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Serve Qwen4-35B-A3B (FITQ 3.20 bpw) with TensorFold 1.3.10 in Docker on one RTX 3090 (24 GB):
# runs scripts/prepare.sh when the image or checkpoint check is not current, launches
# tensorfold-native serve on port 8000 with the standalone DFlash2 drafter and int8 KV cache,
# waits until /health answers, then runs a live /v1/chat/completions smoke test.
# Stop it with ./stop.sh.
#
# Usage: ./start.sh [restart] [extra tensorfold-native serve args]
#   ./start.sh                                                    # 1 x 256K window (CONTEXT=266240), int8 KV, DFlash2
#   ./start.sh restart                                            # stop, then start again (new args validated before stopping)
#   PARALLEL=4 CONTEXT=98304 ./start.sh restart                   # 4 x 96K multi-session, int8 KV, DFlash2
#   DRAFTS=0 ./start.sh restart                                   # disable drafting (--no-drafts)
#   VISION=0 ./start.sh restart                                   # text-only (saves ~1.52 GiB VRAM)
#   DRY_RUN=1 ./start.sh                                          # print the docker command and exit
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# Settings, from the environment or ./.env (scripts/config.sh):
#   serving  CONTEXT, PARALLEL, MAX_TOKENS, KV_DTYPE (int8|bf16), THINKING, REASONING_EFFORT,
#            DRAFTS, VISION, VISION_URLS, VISION_MAX_IMAGES, VISION_IMAGE_TOKENS,
#            TEMPERATURE, TOP_P, TOP_K, PROMPT_CACHE_GIB, SERVED_NAME, HOST, PORT
#   files    MODEL_DIR, DRAFTER_DIR, KERNEL_CACHE, STATE_DIR
#   image    IMAGE, TF_REPO, TF_REF, SM, ZIG_CPU, ZIG_VERSION, CONTAINER_NAME
#   setup    PREPARE (auto | 1 | 0), FOREGROUND=1, WAIT_TIMEOUT, DRY_RUN=1,
#            MEM_NEED_GIB, HOST_MEM_FLOOR_GIB, HOST_MEM_OOM_GIB, MEM_CHECK=0
#   engine   TENSORFOLD_*, TF_QWEN4_*, TF_FLASHNEXT_*, TF_FITQ_*, TF_QMMF_*, TF_REASONING_*,
#            TF_TOOL_CALL_* pass into the container (TENSORFOLD_API_KEY by name only)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help) usage; exit 0 ;;
esac
for arg in "$@"; do [[ "$arg" == -h || "$arg" == --help ]] && { usage; exit 0; }; done

[[ "$GPU_ID" =~ ^[0-9]+$ ]] || die "GPU_ID must be a single GPU index (0, 1, ...), not $GPU_ID"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT is a token count up to 1048576, not $CONTEXT"
[[ "$PARALLEL" =~ ^([1-9]|1[0-6])$ ]] || die "PARALLEL is 1 to 16, not $PARALLEL"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS is a token count, not $MAX_TOKENS"
for v in THINKING DRAFTS VISION VISION_URLS; do [[ "${!v}" =~ ^[01]$ ]] || die "$v is 0 or 1, not ${!v}"; done
[[ -z "$REASONING_EFFORT" || "$REASONING_EFFORT" =~ ^(minimal|low|medium|high|xhigh|max|0(\.[0-9]+)?)$ ]] ||
  die "REASONING_EFFORT is minimal, low, medium, high, xhigh, max or a number in [0, 0.99], not $REASONING_EFFORT (use THINKING=0 to disable thinking)"
[[ "$KV_DTYPE" =~ ^(bf16|int8)$ ]] || die "KV_DTYPE is bf16 or int8, not $KV_DTYPE"
DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1

SERVE_ARGS=(--context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS"
            --temperature "$TEMPERATURE" --top-p "$TOP_P" --top-k "$TOP_K")
if [[ "$THINKING" == 1 ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
[[ -z "$REASONING_EFFORT" ]] || SERVE_ARGS+=(--reasoning-effort "$REASONING_EFFORT")
if [[ "$DRAFTS" == 1 ]]; then SERVE_ARGS+=(--drafter "$DRAFTER_MOUNT"); else SERVE_ARGS+=(--no-drafts); fi
if [[ "$VISION" == 1 ]]; then
  SERVE_ARGS+=(--vision)
  [[ "$VISION_URLS" == 1 ]] && SERVE_ARGS+=(--vision-urls)
  [[ -z "$VISION_MAX_IMAGES" ]] || SERVE_ARGS+=(--vision-max-images "$VISION_MAX_IMAGES")
  [[ -z "$VISION_IMAGE_TOKENS" ]] || SERVE_ARGS+=(--vision-image-tokens "$VISION_IMAGE_TOKENS")
fi
[[ "$KV_DTYPE" == bf16 ]] || SERVE_ARGS+=(--kv-cache "$KV_DTYPE")
[[ -z "$PROMPT_CACHE_GIB" ]] || SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB")
USER_ARGS=("$@")

arg_value() {
  local flag=$1 value="" i
  local -a all=("${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
  for (( i = 0; i < ${#all[@]}; i++ )); do
    case "${all[i]}" in
      "$flag") value="${all[i + 1]:-}" ;;
      "$flag="*) value="${all[i]#*=}" ;;
    esac
  done
  echo "$value"
}

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

HAVE_DOCKER=0; command -v docker >/dev/null 2>&1 && HAVE_DOCKER=1
running() { (( HAVE_DOCKER )) && [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

B=$'\033[1m'; M=$'\033[1;35m'; G=$'\033[1;32m'; D=$'\033[2m'; R=$'\033[0m'
[[ -t 1 ]] || { B=; M=; G=; D=; R=; }
source ./scripts/banner.sh
echo
banner
printf '\n%s  FITQ TensorFold Start Script (%s)%s\n' "$M" "$GPU_LABEL" "$R"
printf '%s  %s · GPU %s (sm_%s) · %s at once · %s-token window · %s KV · drafts %s · port %s%s\n\n' \
  "$D" "$MODEL_LABEL" "$GPU_ID" "$SM" "$(arg_value --parallel)" "$(arg_value --context)" "$KV_DTYPE" "$(drafts_label)" "$PORT" "$R"
STEPS=5
step() { printf '%s[%s/%s]%s %s%s%s\n' "$M" "$1" "$STEPS" "$R" "$B" "$2" "$R"; }

if (( ! HAVE_DOCKER )); then
  if (( DRY )); then warn "docker is not installed (DRY_RUN continues)"
  else die "docker is not installed"; fi
fi
mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
if command -v flock >/dev/null 2>&1; then
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || die "another ./start.sh is already running; wait for it to finish"
elif (( ! DRY )); then
  die "flock is not installed"
fi
(( DRY )) && log "DRY_RUN=1: printing the docker command; nothing is stopped or started"

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "not answering yet"), port $PORT): nothing to do."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

step 1 "Setup: image and checkpoint"
if [[ "${PREPARE:-auto}" == 1 || ( "${PREPARE:-auto}" != 0 && "$(prepared_state 2>/dev/null)" != "$(cat "$PREPARED_MARKER" 2>/dev/null)" ) ]]; then
  if (( DRY )); then log "DRY_RUN: scripts/prepare.sh would run now"
  else
    log "Not ready yet: running scripts/prepare.sh"
    ./scripts/prepare.sh
  fi
else
  log "Ready: $IMAGE (patches $(image_hash)) and $MODEL_DIR"
fi
why="scripts/prepare.sh did not"; [[ "${PREPARE:-auto}" == 0 ]] && why="PREPARE=0 skipped scripts/prepare.sh, which would"
(( DRY )) && why="DRY_RUN: scripts/prepare.sh would"
missing() { if (( DRY )); then warn "$1"; else die "$1"; fi; }
have_image=0
if (( HAVE_DOCKER )) && docker image inspect "$IMAGE" >/dev/null 2>&1; then
  have_image=1
else
  missing "image $IMAGE missing: $why build it"
fi
if (( have_image )); then
  kernels=$(docker image inspect -f '{{index .Config.Labels "tf.kernels"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$kernels" == embedded ]] || missing "$IMAGE is not an image of this recipe (tf.kernels=${kernels:-?}): scripts/prepare.sh --rebuild"
fi
KCACHE=""
(( have_image )) && KCACHE=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
[[ "$KCACHE" =~ ^[0-9a-f]{12}$ ]] || KCACHE=$(image_hash)
[[ -f "$MODEL_DIR/config.json" && -f "$MODEL_DIR/$MODEL_FILE" && -f "$MODEL_DIR/model.fitq" && -f "$MODEL_DIR/tiktoken.model" ]] ||
  missing "$MODEL_DIR holds no complete Qwen4 FITQ checkpoint (config.json, tiktoken.model, $MODEL_FILE, model.fitq): scripts/fetch.sh or set MODEL_DIR"
DRAFT_MOUNT=()
if [[ "$DRAFTS" == 1 ]]; then
  [[ -f "$DRAFTER_DIR/config.json" && -f "$DRAFTER_DIR/$DRAFTER_FILE" ]] ||
    missing "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_FILE): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  DRAFT_MOUNT=(-v "$DRAFTER_DIR":"$DRAFTER_MOUNT":ro)
fi

step 2 "Checks: arguments, previous server, port, memory"
if (( have_image )); then
  code=0
  docker run --rm --network none --entrypoint /opt/tensorfold/native/bin/tensorfold-native "$IMAGE" \
    serve /nonexistent/argument-check --name "$SERVED_NAME" --host "$HOST" --port "$PORT" "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"} \
    >/dev/null 2>"$STATE_DIR/args.err" || code=$?
  if (( code == 2 )) || ! grep -q 'neither a directory' "$STATE_DIR/args.err"; then
    if (( DRY )); then warn "DRY_RUN: tensorfold-native rejects these arguments: $(grep -v '^usage:' "$STATE_DIR/args.err" | tail -1)"
    else cat "$STATE_DIR/args.err" >&2; die "tensorfold-native serve rejects these arguments; nothing was changed"; fi
  fi
fi
if (( DRY )); then
  running && log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first"
elif [[ "$MODE" == restart ]] && running; then
  ./stop.sh
elif [[ "$MODE" == start ]] && running; then
  log "A server was left running: stopping it, then starting"
  ./stop.sh
fi
if (( ! DRY && HAVE_DOCKER )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  log "Removing the previous container $CONTAINER_NAME"
  mkdir -p "$LOG_DIR"
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi
if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
  if (( DRY )); then log "DRY_RUN: port $PORT is in use"
  else die "port $PORT is already in use: $(ss -ltnp "sport = :$PORT" 2>/dev/null | tail -n +2)"; fi
fi
need_gib=${MEM_NEED_GIB:-$(mem_need_gib "$(arg_value --context)" "$(arg_value --parallel)")}
host_avail_gb=""
if [[ -r /proc/meminfo ]]; then
  host_avail_gb=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( host_avail_gb < HOST_MEM_FLOOR_GIB )); then
    hmsg="host has only ${host_avail_gb} GiB RAM free; Qwen4-35B-A3B keeps the ~20.5 GB n-gram PLE table in host RAM (floor HOST_MEM_FLOOR_GIB=${HOST_MEM_FLOOR_GIB})"
    if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$hmsg"; else die "$hmsg (MEM_CHECK=0 starts anyway)"; fi
  fi
elif (( DRY )); then
  warn "cannot read /proc/meminfo on this host (DRY_RUN continues; Linux host needs >= ${HOST_MEM_FLOOR_GIB} GiB free RAM)"
fi
gpu_free_mib=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9' || true)
if [[ -z "$gpu_free_mib" ]]; then
  if (( DRY )); then
    warn "cannot query free VRAM on GPU $GPU_ID via nvidia-smi (DRY_RUN continues; estimated need ~${need_gib} GiB VRAM)"
  else
    die "cannot query free VRAM on GPU $GPU_ID via nvidia-smi"
  fi
else
  avail_gb=$(( gpu_free_mib / 1024 ))
  if (( avail_gb >= need_gib )); then
    log "Arguments OK, port $PORT free, GPU $GPU_ID has ${avail_gb} GiB VRAM free (needs ~${need_gib} GiB; host ${host_avail_gb:-?} GiB free, floor ${HOST_MEM_FLOOR_GIB} GiB)"
  else
    msg="GPU $GPU_ID has only ${avail_gb} GiB VRAM free; $(arg_value --parallel) windows of $(arg_value --context) tokens need ~${need_gib} GiB"
    if (( DRY )) || [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$msg"; else die "$msg (MEM_CHECK=0 starts anyway)"; fi
  fi
fi

ENV_ARGS=()
while IFS='=' read -r name _; do
  [[ "$name" == TENSORFOLD_API_KEY ]] && continue
  ENV_ARGS+=(-e "$name=${!name}")
done < <(env | grep -E '^(TENSORFOLD|TF_QWEN4|TF_FLASHNEXT|TF_FITQ|TF_QMMF|TF_REASONING|TF_TOOL_CALL)_[A-Z0-9_]+=' || true)
KEY_ARGS=(); [[ -z "${TENSORFOLD_API_KEY:-}" ]] || { export TENSORFOLD_API_KEY; KEY_ARGS=(-e TENSORFOLD_API_KEY); }

step 3 "Launch: container $CONTAINER_NAME (GPU $GPU_ID)"
log "tensorfold-native serve $MODEL_MOUNT --name $SERVED_NAME --host $HOST --port $PORT ${SERVE_ARGS[*]}${USER_ARGS:+ ${USER_ARGS[*]}}"
here_cmd=(docker run -d --name "$CONTAINER_NAME"
          --gpus "device=${GPU_ID}" --ipc=host --network host
          --ulimit memlock=-1 --ulimit stack=67108864
          ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} ${KEY_ARGS[@]+"${KEY_ARGS[@]}"}
          -v "$MODEL_DIR":"$MODEL_MOUNT":ro
          ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"}
          -v "$KERNEL_CACHE/$KCACHE":/cache
          "$IMAGE"
          tensorfold-native serve "$MODEL_MOUNT" --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
          "${SERVE_ARGS[@]}" ${USER_ARGS[@]+"${USER_ARGS[@]}"})
if (( DRY )); then
  printf '[dry-run]\n  %s\n' "$(printf '%q ' "${here_cmd[@]}" | sed 's/ $//')"
  exit 0
fi
"${here_cmd[@]}" >/dev/null

if [[ "${FOREGROUND:-0}" == 1 ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

step 4 "Loading: ~$WEIGHTS_GIB GiB on GPU + ~20.5 GB host-RAM PLE table and $(drafts_label) drafter"
NOISE='^\s*$|^=+$|^NVIDIA Release|Copyright|All rights reserved|Container image|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
docker logs -f "$CONTAINER_NAME" > >(grep --line-buffered -v -E "$NOISE" | sed -u "s/^/  ${D}│${R} /") 2>&1 &
LOGS_PID=$!
trap 'kill $LOGS_PID 2>/dev/null || true' EXIT
loaded_gib() {
  local pids
  pids=$(docker top "$CONTAINER_NAME" -eo pid 2>/dev/null | tail -n +2 | paste -sd'|')
  [[ -n "$pids" ]] || { echo 0; return; }
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v re="^($pids)$" '$1 ~ re { s += $2 } END { printf "%.1f", s / 1024 }'
}
fail() {
  kill $LOGS_PID 2>/dev/null || true
  sleep 0.5
  printf '\n%s── last server log lines ──%s\n' "$D" "$R"
  docker logs --tail 40 "$CONTAINER_NAME" 2>&1 | sed 's/^/  │ /'
  die "$1"
}
start=$SECONDS
next_beat=15
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  running || fail "the server exited (code $(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME")) before it was ready"
  (( SECONDS - start < WAIT_TIMEOUT )) || fail "not ready after ${WAIT_TIMEOUT}s; it is still running: docker logs -f $CONTAINER_NAME"
  a=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( a < HOST_MEM_OOM_GIB )); then
    docker stop -t 5 "$CONTAINER_NAME" >/dev/null 2>&1 || true
    fail "only $a GiB host memory left while loading (HOST_MEM_OOM_GIB $HOST_MEM_OOM_GIB): stopped"
  fi
  if (( SECONDS - start >= next_beat )); then
    gfree=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%.1f", $1 / 1024}')
    printf '  %s⋯ %ss elapsed, %s GiB on GPU %s (%s GiB VRAM free, %s GiB host free)%s\n' "$D" "$((SECONDS - start))" "$(loaded_gib)" "$GPU_ID" "${gfree:-?}" "$a" "$R"
    next_beat=$((next_beat + 15))
  fi
  sleep 3
done
kill $LOGS_PID 2>/dev/null || true
sleep 0.3
LOADED_S=$((SECONDS - start))
log "Server answered after ${LOADED_S}s"

step 5 "Smoke test: one chat completion"
SERVED=$(served_name || echo "$SERVED_NAME")
body="{\"model\": \"$SERVED\", \"max_tokens\": 256, \"temperature\": 0, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Reply with OK.\"}]}"
if smoke=$(curl -s --max-time 180 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
           python3 -c 'import json,sys; r = json.load(sys.stdin); m = r["choices"][0]["message"]; c = (m.get("content") or m.get("reasoning") or m.get("reasoning_content") or "").strip(); assert c; print(repr(c[:40]) + ",", r["usage"]["completion_tokens"], "tokens")' 2>/dev/null); then
  log "OK: $smoke"
else
  fail "the smoke test request failed; the server is still running"
fi

IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
[[ -n "$IP" ]] || IP=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '/src/ {for (i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}' || true)
[[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] || IP="$HOST"
printf '\n%s  ✔ %s is now LIVE! on port %s%s\n\n' "$G" "$SERVED" "$PORT" "$R"
cat <<EOF
    API      http://${IP:-<host-address>}:$PORT/v1   (model: $SERVED)
    GPU      GPU $GPU_ID ($GPU_LABEL, sm_$SM) · ${avail_gb} GiB VRAM was free
    Loaded   in ${LOADED_S}s
    Model    $MODEL_DIR ($QUANT_LABEL)
    Window   $(arg_value --context) tokens · $(arg_value --parallel) at once · $KV_DTYPE KV · drafts $(drafts_label)
    Logs     docker logs -f $CONTAINER_NAME
    Restart  ./start.sh restart
    Stop     ./stop.sh

EOF
