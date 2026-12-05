#!/bin/bash
# stop every serving-agent driver + ergo-nq (checkpoint before host reboot)
for p in $(pgrep -f "^/bin/bash /data/Jarrel/ergo-nq/serve/(after_tier|after_port|tiertest|wmoe|go_after|handoff[0-9]|freeze_hold|k2_b0d)\.sh|^/bin/bash \./(ksweep[0-9]?|reboot|go_lw[0-9]?|go_sweep)\.sh|^bash sweep[0-9]?\.sh|^bash /data/Jarrel/ergo-nq/serve/boot\.sh|^bash -c until"); do kill $p 2>/dev/null; kill -CONT $p 2>/dev/null; done
docker rm -f ergo-nq >/dev/null 2>&1
for i in 1 2 3 4 5 6 7 8; do docker ps -a --format '{{.Names}}' | grep -q '^ergo-nq$' || break; sleep 10; docker rm -f ergo-nq >/dev/null 2>&1; done
rm -f /data/Jarrel/ergo-nq/serve/HOLD /data/Jarrel/ergo-nq/serve/HOLD2 /data/Jarrel/ergo-nq/serve/build/knobs/pf_prof /data/Jarrel/ergo-nq/serve/build/knobs/blk_div
echo "stopped $(date -u +%T)"
