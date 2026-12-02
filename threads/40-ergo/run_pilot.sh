#!/bin/bash
# T40 pilot gate: 3 layers (early/mid/late) x 3 experts (busiest / median / least routed by capture load) x 4 arms.
#   arms: full/b15, full1s/b15, glm/b15, full1s/b15d.  GPU0: full, full1s; GPU1: glm, full1s-b15d.  Then pilot_eval.
set -e
cd "$(dirname "$0")"
PY=/data/Jarrel/nqenv/bin/python
P=/data/Jarrel/ergo-nq/pilot
CAP=/pool/jarrelscy/ergo-nq-cap
mkdir -p $P
LAYERS="2 33 62"
$PY - <<PYEOF > $P/experts.json
import json, numpy as np
out = {}
for L in (2, 33, 62):
    ld = sum(np.array(json.load(open(f"$CAP/L{L}/r{r}.done.json"))["load"]) for r in (0, 1))
    o = np.argsort(ld)
    out[L] = dict(busiest=int(o[-1]), median=int(o[128]), least=int(o[0]), load={int(e): int(ld[e]) for e in (o[-1], o[128], o[0])})
print(json.dumps(out))
PYEOF
cat $P/experts.json
arm() {  # gpu name recipe cfg
  for L in $LAYERS; do
    EL=$($PY -c "import json;d=json.load(open('$P/experts.json'))['$L'];print(f\"{d['busiest']},{d['median']},{d['least']}\")")
    CUDA_VISIBLE_DEVICES=$1 $PY enc_layer.py --layer $L --expert-list $EL --work $P/$2 --recipe $3 --cfg $4 --mem-frac 0.45 >> $P/enc_$2.log 2>&1
  done
}
( arm 0 full full b15; arm 0 full1s full1s b15 ) &
( arm 1 glm glm b15; arm 1 full1s_b15d full1s b15d ) &
wait
for a in full full1s glm full1s_b15d; do
  for L in $LAYERS; do
    EL=$($PY -c "import json;d=json.load(open('$P/experts.json'))['$L'];print(f\"{d['busiest']},{d['median']},{d['least']}\")")
    CUDA_VISIBLE_DEVICES=0 $PY pilot_eval.py --work $P/$a --layer $L --experts $EL --tag $a 2>/dev/null | grep '^{' >> $P/eval.jsonl
  done
done
echo PILOT_DONE
