#!/bin/bash
# Ergo NestQuant 1.5/4 — one-stop start script (4x RTX PRO 6000 Blackwell / any 4x 96 GB SM120 box, Docker + NVIDIA
# container toolkit, ~630 GB disk, hf CLI). Nothing is repacked: the HF repo IS the serve format.
#
#   ./start_ergo.sh download [DIR]             hf download jarrelscy/Ergo-NestQuant-1.5-4bit -> DIR (default ./Ergo-NestQuant-1.5-4bit)
#   ./start_ergo.sh shard DIR /d1,/d2,/d3,/d4  optional: spread the expert shards over several NVMe drives (each copy is
#                                               sha256-checked, then the file in DIR becomes a symlink): more SSD bandwidth
#                                               for the 4-bit hot-set swaps and layer-major prefill
#   ./start_ergo.sh stripe DIR PATTERN W       optional, recommended: speed-proportional stripe copy of the 4-bit residuals
#                                               (~360 GB in total), e.g. stripe DIR "/mnt/ssd{d}/ergo" "0:7.0,1:7.0,2:3.5"
#                                               (drive id : measured GiB/s). Serve with the same STRIPE=PATTERN STRIPE_W=W.
#   ./start_ergo.sh up DIR                     serve on :${PORT:-8001} (OpenAI API, model names ergo-nq / local); env knobs: serve_ergo.sh
#                                               DSpark FP8 draft (SPEC_K 3) from DIR/draft; without it: no speculative decoding
#   ./start_ergo.sh down
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=${ERGO_REPO:-jarrelscy/Ergo-NestQuant-1.5-4bit}
cmd=${1:-help}; DIR=$(realpath -m "${2:-./Ergo-NestQuant-1.5-4bit}")
case "$cmd" in
  download)
    command -v hf >/dev/null || { echo "need the hf CLI: pip install -U 'huggingface_hub[cli]'"; exit 1; }
    HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1} hf download "$REPO" --local-dir "$DIR"
    echo "downloaded to $DIR" ;;
  shard)
    [ -n "$3" ] || { echo "usage: $0 shard DIR /drive1,/drive2,..."; exit 1; }
    python3 "$HERE/shard_nvme.py" --src "$DIR" --serve "$DIR" --drives "$3" --jobs 4 ;;
  stripe)
    [ -n "$4" ] || { echo "usage: $0 stripe DIR \"/mnt/ssd{d}/ergo\" \"0:7.0,1:7.0\""; exit 1; }
    python3 "$HERE/stripe_nvme.py" --serve "$DIR" --out "$3" --w "$4" --jobs ${JOBS:-4}
    python3 "$HERE/stripe_nvme.py" --serve "$DIR" --out "$3" --w "$4" --jobs ${JOBS:-4} --verify | grep -v 'verify OK' || true
    echo "serve with: STRIPE='$3' STRIPE_W='$4' $0 up $DIR" ;;
  up)
    [ -f "$DIR/layers/L1/manifest.json" ] && [ -f "$DIR/model/config.json" ] || { echo "no weights at $DIR (run: $0 download $DIR)"; exit 1; }
    M="-v $DIR:$DIR:ro"
    if [ -z "${DRAFT:-}" ]; then
      if [ -f "$DIR/draft/config.json" ]; then export DRAFT="$DIR/draft"
      else echo "note: no $DIR/draft: serving without speculative decoding"; export SPEC_K=""; fi
    fi
    for t in $(find "$DIR/layers" -type l -exec readlink {} \; 2>/dev/null | awk -F/ '{print "/"$2}' | sort -u); do M="$M -v $t:$t:ro"; done
    if [ -n "${STRIPE:-}" ]; then        # stripe copy (see: stripe): mount each drive's stripe dir
      for i in $(echo "${STRIPE_W:?set STRIPE_W with STRIPE}" | tr ',' '\n' | cut -d: -f1); do sd="${STRIPE//\{d\}/$i}"; M="$M -v $sd:$sd:ro"; done
    fi
    ART="$DIR" MOUNTS="${MOUNTS:-$M}" BUILD="${BUILD:-$DIR/.build}" bash "$HERE/serve_ergo.sh"
    echo "waiting for :${PORT:-8001}/health (first start: JIT build + 50 GB/GPU load + hot set, ~10-20 min)"
    for i in $(seq 1 720); do
      [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:${PORT:-8001}/health)" = 200 ] && { echo "ready"; exit 0; }
      [ "$(docker inspect -f '{{.State.Running}}' ${NAME:-ergo-nq} 2>/dev/null)" = true ] || { docker logs --tail 50 ${NAME:-ergo-nq}; exit 1; }
      sleep 5
    done; echo "not ready after 60 min: docker logs ${NAME:-ergo-nq}"; exit 1 ;;
  down) docker stop ${NAME:-ergo-nq} ;;
  *) sed -n 2,15p "$0" ;;
esac
