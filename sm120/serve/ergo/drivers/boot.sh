#!/bin/bash
# boot the 1M base config (MNBT ${MNBT:-2048}) with optional SPEC_K/DRAFT; waits for health + first request (slot growth)
docker rm -f ergo-nq >/dev/null 2>&1
cd ${NQ:-/data/Jarrel/ergo-nq/nq}/sm120/serve/ergo   # snapshot boots use the snapshot serve script + overlay generator
M=${MNBT:-2048}; KV=${KVMEM:-$([ $M -gt 2048 ] && echo 9450000000 || echo 8900000000)}
DOCKER_OPTS="--cap-add SYS_PTRACE" PORT=8011 NHOT=${NHOT:-44} MNBT=$M MAXLEN=1048576 UTIL=0.965 KVMEM=$KV \
 EXTRA_ENV="-e ERGO_SPARE=64 -e ERGO_ROUTELOG=/ergobuild/routelog_${TAG:-x} -e ERGO_EMBED_BF16=1 -e ERGO_PF_G=8 -e ERGO_GROW_RESERVE_GB=${RES:-3} $XENV" \
 EXTRA_ARGS="--max-logprobs 64 $XARGS" bash serve_ergo.sh 2>&1 | tail -2
sleep 30
until curl -s -o /dev/null -w "%{http_code}" localhost:8011/health | grep -q 200 || [ "$(docker inspect -f '{{.State.Running}}' ergo-nq)" != true ]; do sleep 10; done
curl -s -o /dev/null -w "health %{http_code}\n" localhost:8011/health
cd gates && ERGO_URL=http://localhost:8011 timeout 900 /data/Jarrel/nqenv/bin/python probes.py 2>&1 | cut -c1-110
docker logs ergo-nq 2>&1 | grep "TP1" | grep grown | cut -c60-200
