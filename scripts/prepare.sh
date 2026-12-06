#!/usr/bin/env bash
# Copyright 2026 Morrowmake
# SPDX-License-Identifier: Apache-2.0
#
# Prepare this host (1x RTX 3090, 24 GB, sm_86) to serve Qwen4-35B-A3B (FITQ 3.20 bpw)
# with TensorFold 1.3.10 in Docker:
#   1. preflight: host RAM (>= 28 GiB for host-RAM PLE table), Docker daemon, NVIDIA driver/GPU, disk space
#   2. image: pinned TensorFold 1.3.10 (2866350d5c) + patches/*.patch built with pinned Zig 0.17.0, plus libtfgrammar.so
#   3. checkpoints: fetch (if missing), ensure model.fitq / drafter.fitq symlinks, validate FITQ magic +
#      config.json + tiktoken.model + DFlash2 config, and SHA-256 verify (cached by size and mtime in STATE_DIR)
# ./start.sh runs this automatically when needed. Safe to re-run.
# Pass --rebuild to rebuild the Docker image from scratch, --rehash to re-verify SHA-256.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

REBUILD=0
REHASH=0
for arg in "$@"; do
  case "$arg" in
    --rebuild) REBUILD=1 ;;
    --rehash) REHASH=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) die "unknown argument: $arg" ;;
  esac
done

mkdir -p "$KERNEL_CACHE" "$STATE_DIR"
exec 9>"$STATE_DIR/prepare.lock"
flock -n 9 || die "another prepare.sh is already running; wait for it or stop it"

log "Preflight checks (GPU $GPU_ID, $GPU_LABEL, sm_$SM, arch $HOST_ARCH)"
[[ "$GPU_ID" =~ ^[0-9]+$ ]] || die "GPU_ID must be a single GPU index (0, 1, ...), not $GPU_ID"
_mem_here=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
if (( _mem_here < HOST_MEM_FLOOR_GIB )); then
  _msg="only ${_mem_here} GiB host MemAvailable (floor is HOST_MEM_FLOOR_GIB=$HOST_MEM_FLOOR_GIB for the ~20.5 GB host-RAM PLE table): stop other work first"
  if [[ "${MEM_CHECK:-1}" == 0 ]]; then warn "$_msg"; else die "$_msg (MEM_CHECK=0 continues anyway)"; fi
fi
log "Host memory: ${_mem_here} GiB MemAvailable (floor $HOST_MEM_FLOOR_GIB GiB)"
command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot talk to the docker daemon (is your user in the docker group?)"
if ! command -v nvidia-smi >/dev/null; then
  die "nvidia-smi not found: is the NVIDIA driver installed?"
elif ! _gpu_row=$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total,memory.free,memory.used --format=csv,noheader,nounits 2>/dev/null); then
  die "nvidia-smi cannot query GPU $GPU_ID: check the NVIDIA driver and GPU_ID"
else
  log "GPU $GPU_ID: $_gpu_row MiB (name, total, free, used)"
fi
docker info 2>/dev/null | grep -qi nvidia || warn "docker does not list an nvidia runtime; --gpus device=$GPU_ID may fail"

PATCHES_HASH=$(image_hash)
built_hash=$(docker image inspect -f '{{index .Config.Labels "tf.patches"}}' "$IMAGE" 2>/dev/null || true)
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }
DOCKER_ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
need_img=0; [[ $REBUILD -eq 0 && "$built_hash" == "$PATCHES_HASH" ]] || need_img=$IMAGE_FREE_GB
have=$(free_gb "$DOCKER_ROOT"); have=${have:-0}
(( have >= need_img )) || die "only ${have} GB free under Docker's root ($DOCKER_ROOT); the image needs ~${need_img} GB"
log "Disk: ${have} GB free under Docker's root"

if [[ $REBUILD -eq 1 || "$built_hash" != "$PATCHES_HASH" ]]; then
  log "Building $IMAGE (TensorFold ${TF_REF:0:12}, Zig $ZIG_VERSION ($ZIG_ARCH), sm_$SM, cpu=$ZIG_CPU, patches $PATCHES_HASH)"
  ctx=$(mktemp -d "$STATE_DIR/build.XXXXXX")
  trap 'rm -rf -- "$ctx"' EXIT
  mkdir -p "$ctx/patches"
  shopt -s nullglob
  patch_files=(patches/*.patch)
  shopt -u nullglob
  if (( ${#patch_files[@]} > 0 )); then
    cp -- "${patch_files[@]}" "$ctx/patches/"
  fi
  nocache=(); [[ $REBUILD -eq 1 ]] && nocache=(--no-cache)
  cat <<'DOCKERFILE' > "$ctx/Dockerfile"
ARG BUILD_BASE_IMAGE=nvidia/cuda:13.3.1-devel-ubuntu24.04
ARG RUNTIME_BASE_IMAGE=nvidia/cuda:13.3.1-runtime-ubuntu24.04

FROM ${BUILD_BASE_IMAGE} AS toolchain
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl git xz-utils && \
    rm -rf /var/lib/apt/lists/*

FROM toolchain AS build
ARG ZIG_VERSION
ARG ZIG_ARCH
ARG ZIG_SHA256
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-${ZIG_ARCH}-linux-${ZIG_VERSION}.tar.xz" && \
    echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c - && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz && \
    /opt/zig/zig version
ARG TF_REPO
ARG TF_REF
RUN git init -q /tensorfold && cd /tensorfold && git remote add origin "${TF_REPO}" && \
    git fetch -q --depth 1 origin "${TF_REF}" && git checkout -q --detach FETCH_HEAD && \
    test "$(git rev-parse HEAD)" = "${TF_REF}"
COPY patches /opt/tf-patches
RUN cd /tensorfold && \
    for p in /opt/tf-patches/*.patch; do \
      [ -e "$p" ] || continue; \
      echo "applying $p"; \
      git apply --check "$p" && git apply --whitespace=nowarn "$p" || exit 1; \
    done
ARG SM=86
ARG ZIG_CPU=x86_64_v3
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    cd /tensorfold && \
    /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm="${SM}" -Dcpu="${ZIG_CPU}" \
      -Doptimize=fast -Dstrip=true --prefix /opt/tensorfold -j"$(nproc)" native && \
    test -x /opt/tensorfold/native/bin/tensorfold-native
ARG XGRAMMAR_REPO
ARG XGRAMMAR_TAG
ARG XGRAMMAR_REF
RUN --mount=type=cache,id=tensorfold-zig-global,target=/root/.cache/zig \
    git clone -q --depth 1 --branch "${XGRAMMAR_TAG}" --recurse-submodules --shallow-submodules "${XGRAMMAR_REPO}" /opt/xgrammar && \
    test "$(git -C /opt/xgrammar rev-parse HEAD)" = "${XGRAMMAR_REF}" && \
    cd /tensorfold && /opt/zig/zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=fast --prefix /opt/tensorfold -j"$(nproc)" && \
    test -s /opt/tensorfold/native/lib/libtfgrammar.so && \
    mkdir -p /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar && \
    cp /opt/xgrammar/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-Apache-2.0.txt && \
    cp /opt/xgrammar/NOTICE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/xgrammar-NOTICE.txt && \
    cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar/dlpack-Apache-2.0.txt
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold && \
    for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done
ARG TF_ASSETS_URL
ARG TF_ASSETS_SHA256
RUN curl -fsSL --retry 3 -o /tmp/tf-assets.tar.gz "${TF_ASSETS_URL}" && \
    echo "${TF_ASSETS_SHA256}  /tmp/tf-assets.tar.gz" | sha256sum -c - && \
    mkdir -p /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra && \
    tar -xzf /tmp/tf-assets.tar.gz --strip-components=5 \
      -C /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra \
      tensorfold-1.3.10-macos-arm64/share/tensorfold/tokenizers/qwen4-ultra && \
    rm -f /tmp/tf-assets.tar.gz && \
    printf '%s\n' \
      'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra/tokenizer.json' \
      '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra/chat_template.jinja' \
      'bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a  /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra/LICENSE.qwen-tokenizer' \
      '4dd2585c73d0ee8b1640dd6c6524cb9265ca2b0f8a30d3726173df7f5dc861a1  /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra/provenance.json' \
      | sha256sum -c -

FROM ${RUNTIME_BASE_IMAGE}
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold /opt/tensorfold
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native && \
    ln -sfn /cache /root/.cache && \
    tensorfold-native --version
ARG PATCHES_HASH
ARG SM=86
LABEL tf.patches=${PATCHES_HASH} tf.kernels=embedded tf.sm=${SM}
ENV CUDA_CACHE_PATH=/cache/nv XDG_CACHE_HOME=/cache
WORKDIR /workspace
DOCKERFILE
  if docker buildx version >/dev/null 2>&1; then
    _bk=1
  else
    _bk=0
    log "docker buildx plugin not installed; using classic docker build (DOCKER_BUILDKIT=0)"
    sed -i 's/^RUN --mount=[^ ]* \\$/RUN true \&\& \\/' "$ctx/Dockerfile"
  fi
  # shellcheck disable=SC2086
  DOCKER_BUILDKIT="$_bk" docker build ${DOCKER_BUILD_ARGS:-} "${nocache[@]}" -t "$IMAGE" \
    --build-arg BUILD_BASE_IMAGE="$BUILD_BASE_IMAGE" \
    --build-arg RUNTIME_BASE_IMAGE="$RUNTIME_BASE_IMAGE" \
    --build-arg TF_REPO="$TF_REPO" --build-arg TF_REF="$TF_REF" \
    --build-arg SM="$SM" --build-arg ZIG_CPU="$ZIG_CPU" \
    --build-arg ZIG_VERSION="$ZIG_VERSION" --build-arg ZIG_ARCH="$ZIG_ARCH" --build-arg ZIG_SHA256="$ZIG_SHA256" \
    --build-arg XGRAMMAR_REPO="$XGRAMMAR_REPO" --build-arg XGRAMMAR_TAG="$XGRAMMAR_TAG" --build-arg XGRAMMAR_REF="$XGRAMMAR_REF" \
    --build-arg TF_ASSETS_URL="$TF_ASSETS_URL" --build-arg TF_ASSETS_SHA256="$TF_ASSETS_SHA256" \
    --build-arg PATCHES_HASH="$PATCHES_HASH" \
    -f "$ctx/Dockerfile" "$ctx"
  rm -rf -- "$ctx"; trap - EXIT
else
  log "Image $IMAGE already built with patches $PATCHES_HASH"
fi
docker run --rm --network none --entrypoint test "$IMAGE" -x /opt/tensorfold/native/bin/tensorfold-native ||
  die "$IMAGE has no tensorfold-native"
docker run --rm --network none --entrypoint test "$IMAGE" -s /opt/tensorfold/native/share/tensorfold/tokenizers/qwen4-ultra/tokenizer.json ||
  die "$IMAGE is missing pinned Qwen4 tokenizer assets"
log "Image $IMAGE: tensorfold-native, embedded sm_$SM kernels, libtfgrammar, Qwen4 tokenizer assets present"

if [[ "${MODEL_FETCH:-0}" == 1 ]] && ! [[ -s "$MODEL_DIR/$MODEL_FILE" && -s "$MODEL_DIR/config.json" && -s "$MODEL_DIR/tiktoken.model" ]]; then
  log "$MODEL_LABEL is not complete in $MODEL_DIR: fetching it (~$CKPT_GIB GB, resumable)"
  ./scripts/fetch.sh "$MODEL_DIR"
fi
if [[ "$DRAFTS" == 1 && "${DRAFTER_FETCH:-0}" == 1 ]] && ! [[ -s "$DRAFTER_DIR/$DRAFTER_FILE" && -s "$DRAFTER_DIR/config.json" ]]; then
  log "The DFlash2 draft model is not complete in $DRAFTER_DIR: fetching it (~523 MB, resumable)"
  ./scripts/fetch.sh drafter "$DRAFTER_DIR"
fi

log "Verifying checkpoint at $MODEL_DIR ($MODEL_LABEL)"
[[ -d "$MODEL_DIR" ]] || die "MODEL_DIR=$MODEL_DIR is not a directory: point it at the $MODEL_LABEL folder"
if [[ -s "$MODEL_DIR/$MODEL_FILE" && "$MODEL_FILE" != model.fitq ]]; then
  if [[ ! -L "$MODEL_DIR/model.fitq" || "$(readlink "$MODEL_DIR/model.fitq")" != "$MODEL_FILE" ]]; then
    ln -sfn "$MODEL_FILE" "$MODEL_DIR/model.fitq"
  fi
fi
CHECK_PY='
import json, os, sys
d, fname = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(d, "config.json")))
if cfg.get("model_type") != "qwen4_moe":
    sys.exit("model_type is %r, not qwen4_moe" % cfg.get("model_type"))
for req in (fname, "model.fitq", "tiktoken.model"):
    p = os.path.join(d, req)
    if not os.path.isfile(p) or os.path.getsize(p) == 0:
        sys.exit("missing or empty %s" % req)
fpath = os.path.join(d, fname)
with open(fpath, "rb") as fh:
    magic = fh.read(4)
if magic != b"FITQ":
    sys.exit("%s magic is %r, expected b\"FITQ\"" % (fname, magic))
t = cfg.get("text_config") or {}
print("qwen4_moe, FITQ (%s, %.2f GiB), %d layers, %d experts (top-%d)" % (
    fname, os.path.getsize(fpath) / (1024**3), t.get("num_hidden_layers", 0),
    t.get("num_experts", 0), t.get("num_experts_per_tok", 0)))'
info=$(python3 -I -c "$CHECK_PY" "$MODEL_DIR" "$MODEL_FILE" 2>&1) || die "checkpoint at $MODEL_DIR is not ready: $info"
log "Checkpoint OK: $info"

if [[ "$DRAFTS" == 1 ]]; then
  [[ -s "$DRAFTER_DIR/$DRAFTER_FILE" && -s "$DRAFTER_DIR/config.json" ]] ||
    die "$DRAFTER_DIR holds no DFlash2 draft model (config.json, $DRAFTER_FILE): scripts/fetch.sh drafter, set DRAFTER_DIR, or DRAFTS=0"
  if [[ "$DRAFTER_FILE" != drafter.fitq ]]; then
    if [[ ! -L "$DRAFTER_DIR/drafter.fitq" || "$(readlink "$DRAFTER_DIR/drafter.fitq")" != "$DRAFTER_FILE" ]]; then
      ln -sfn "$DRAFTER_FILE" "$DRAFTER_DIR/drafter.fitq"
    fi
  fi
  DCHECK_PY='
import json, os, sys
d, fname = sys.argv[1], sys.argv[2]
c = json.load(open(os.path.join(d, "config.json")))
df = c.get("dflash_config") or sys.exit("no dflash_config")
if df.get("target_layer_ids") != [19, 23, 27, 31, 35] or df.get("block_size") != 8:
    sys.exit("unexpected Qwen4-35B-A3B dflash_config")
fpath = os.path.join(d, fname)
with open(fpath, "rb") as fh:
    magic = fh.read(4)
if magic != b"FITQ":
    sys.exit("%s magic is %r, expected b\"FITQ\"" % (fname, magic))'
  dinfo=$(python3 -I -c "$DCHECK_PY" "$DRAFTER_DIR" "$DRAFTER_FILE" 2>&1) || die "DFlash2 drafter check failed: $dinfo"
  log "DFlash2 draft OK: $DRAFTER_DIR ($DRAFTER_REPO@${DRAFTER_REV:0:12})"
fi

stamp=$(weights_stamp)
if [[ $REHASH -eq 0 && "$(cat "$VERIFIED_MARKER" 2>/dev/null)" == "$stamp" ]]; then
  log "SHA-256 already verified for these files (same size and mtime; --rehash checks again)"
else
  log "Hashing $MODEL_FILE (~36.2 GB)$( [[ "$DRAFTS" == 1 ]] && echo " and $DRAFTER_FILE"); this takes a moment"
  got=$(sha256sum "$MODEL_DIR/$MODEL_FILE" | cut -d' ' -f1)
  [[ "$got" == "$MODEL_SHA256" ]] || die "$MODEL_FILE SHA-256 is $got, not $MODEL_SHA256 (pinned for $MODEL_LABEL)"
  if [[ "$DRAFTS" == 1 ]]; then
    got=$(sha256sum "$DRAFTER_DIR/$DRAFTER_FILE" | cut -d' ' -f1)
    [[ "$got" == "$DRAFTER_SHA256" ]] || die "$DRAFTER_FILE SHA-256 is $got, not $DRAFTER_SHA256 ($DRAFTER_REPO)"
  fi
  printf '%s' "$stamp" > "$VERIFIED_MARKER"
  log "SHA-256 OK: target ${MODEL_SHA256:0:12}$( [[ "$DRAFTS" == 1 ]] && echo ", DFlash2 ${DRAFTER_SHA256:0:12}")"
fi

prepared_state > "$PREPARED_MARKER"
log "Done. Start the server with ./start.sh (port $PORT)."
