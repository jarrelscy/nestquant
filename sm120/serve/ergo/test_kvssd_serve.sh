#!/bin/bash
# Host-side CPU test of serve_ergo.sh's KV_SSD flags (no container is started: `docker` is a stub that prints the
# docker run arguments; BUILD is a scratch dir, so the live overlay is never regenerated).
#   1. KV_SSD unset: the docker run arguments are identical to the base commit's script (flags-off parity)
#   2. KV_SSD=1: --kv-transfer-config is valid JSON for ErgoSSDConnector/ErgoSSDSpec, --max-num-inflight-kv-loads 1 with
#      DSpark, KVMEM + one draft-pool cap, ERGO_KVSSD=1 + PYTHONPATH + the /kvssd mount
#   3. KV_SSD_DIR on /pool or /nvme*: refused before anything is created
# usage: test_kvssd_serve.sh [base commit, default livegate]
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE=${1:-livegate}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/build/overlay" "$T/build/inc" "$T/base"
cat > "$T/bin/docker" <<'EOS'
#!/bin/bash
if [ "$1" = run ] && [ "$2" = -d ]; then printf '%s\n' "$@" > "$DOCKER_OUT"; fi
exit 0
EOS
chmod +x "$T/bin/docker"
touch "$T/build/inc/cusparse.h"; echo "# stub" > "$T/build/overlay/model.py"; touch -d '+1 day' "$T/build/overlay/model.py"
git -C "$HERE" show "$BASE:sm120/serve/ergo/serve_ergo.sh" > "$T/base/serve_ergo.sh"
run() {   # run <script> <out> [env...]
  local s=$1 o=$2; shift 2
  env -i PATH="$T/bin:/usr/bin:/bin" HOME="$T" VLLM_API_KEY=dummy-test-key NQ=/nqroot BUILD="$T/build" DOCKER_OUT="$o" \
    "$@" bash "$s" > "$o.log" 2>&1
}
norm() { sed -e "s#$HERE#<HERE>#g" -e "s#$T/base#<HERE>#g" "$1"; }
run "$T/base/serve_ergo.sh" "$T/a.args"
run "$HERE/serve_ergo.sh" "$T/b.args"
if diff <(norm "$T/a.args") <(norm "$T/b.args") >/dev/null; then echo "1 KV_SSD unset: docker run args identical to $BASE ($(wc -l < "$T/b.args") args) OK"
else diff <(norm "$T/a.args") <(norm "$T/b.args"); echo "1 FAIL"; exit 1; fi
run "$HERE/serve_ergo.sh" "$T/c.args" KV_SSD=1 KV_SSD_DIR="$T/kvssd" KV_SSD_GB=300
python3 - "$T/a.args" "$T/c.args" "$T/kvssd" <<'EOP'
import json, sys
a = open(sys.argv[1]).read().split("\n"); c = open(sys.argv[2]).read().split("\n")
kx = json.loads(c[c.index("--kv-transfer-config") + 1])
assert kx["kv_connector"] == "ErgoSSDConnector" and kx["kv_connector_module_path"] == "ergo_kvssd", kx
assert kx["kv_role"] == "kv_both" and kx["kv_load_failure_policy"] == "recompute", kx
ex = kx["kv_connector_extra_config"]
assert ex["spec_name"] == "ErgoSSDSpec" and ex["spec_module_path"] == "ergo_kvssd" and ex["root"] == "/kvssd", ex
assert ex["cap_gb"] == 300 and ex["o_direct"] == 1 and ex["crc"] == 1 and ex["ns_salt"], ex
assert c[c.index("--max-num-inflight-kv-loads") + 1] == "1"
assert "--draft-kv-pool" in c and "ERGO_KVSSD=1" in c and f"{sys.argv[3]}:/kvssd" in c
assert "PYTHONPATH=/nq/sm120/serve/ergo/site" in c
ka = int(a[a.index("--kv-cache-memory") + 1]); kc = int(c[c.index("--kv-cache-memory") + 1])
assert kc - ka == int(5120 * 2 * 32800 * 1.1), (ka, kc)
extra = [x for x in c if x not in a]
print("2 KV_SSD=1: kv-transfer-config / inflight loads / KVMEM +%d / env + mount OK (new args: %d)" % (kc - ka, len(extra)))
EOP
set +e
run "$HERE/serve_ergo.sh" "$T/d.args" KV_SSD=1 KV_SSD_DIR=/pool/kvssd_test_should_not_exist; rc=$?
set -e
if [ $rc -ne 0 ] && grep -q "expert-stream drive" "$T/d.args.log" && [ ! -e /pool/kvssd_test_should_not_exist ] && [ ! -e "$T/d.args" ]; then
  echo "3 KV_SSD_DIR on /pool refused, nothing created OK"; else cat "$T/d.args.log"; echo "3 FAIL"; exit 1; fi
echo "ALL OK"
