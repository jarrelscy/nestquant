"""Memory budget of the DFlash2 variant, relative to the measured MTP2 Spark runs.

Every constant is either read from the accepted Spark serving logs or computed
from published file headers; nothing here was measured with DFlash2 on Spark.

    python3 budget.py report          # JSON table used by the README
    python3 budget.py kv-bytes 5      # --kv-cache-memory-bytes for K=5, 65,536 tokens
    python3 budget.py kv-bytes 5 70400

KV pool (pinned vLLM 487ecf187 GLM-5-Next hybrid layout, FP4-g16 MLA, TP1):
  * manager block 14,080 tokens (logged: "Setting attention block size to 14080");
  * one pool block id = 11 MLA pages (14,080 x 320 B) + 11 indexer pages
    (3,520 x 132 B) = 54,672,640 B without the MTP layer (59,642,880 B with it;
    the accepted log shows 12 x 162,201,600 + 12 x 16,727,040 B = 36 blocks);
  * per request: attention ceil(max_len / 14,080); KDA ceil(34 / 11) = 4 groups,
    each 1 + K state blocks under speculative decoding; kpool tail 1; the
    DFlash2 sliding-window group ceil((2,047 + 2 x 1,024) / 704) + 1 = 7 blocks
    at the 704-token padded drafter block (DFLASH2-NQ-BLOCK); plus vLLM's null
    block. dflash2/vllm_overlay/build.py's patched kv_cache_utils.py reproduces
    the accepted log's needed bytes (1,729,643,520 at 262,144, MTP2) and gives
    the DFlash2 numbers below when run on CPU with the same layer specs.
"""
import json,sys

GiB=1<<30
BLOCK_TOKENS=14080
POOL_BLOCK_BYTES=11*(BLOCK_TOKENS*320)+11*(BLOCK_TOKENS//4*132)   # 54,672,640
DRAFT_BLOCK_TOKENS=704
SLOT_RECORD_BYTES=8310784          # one 4-bit expert record (repack rec_bytes)
MTP_LAYER_BYTES=7493399168         # layer 45 tensors in checkpoint 4023870a (headers)
DRAFTER_BYTES=2342169800           # incoai/GLM-5.3-Flash-DFlash2 model.safetensors (BF16)
DRAFTER_RUNTIME_ALLOWANCE=256<<20  # activations, aux hidden states, draft logits (estimate)
UNTESTED_MARGIN=512<<20            # kept free on top of the measured guard headroom
BASE_KV_BYTES=2147483648           # accepted MTP2 runs: 2 GiB at 262,144 tokens
BASE_ACTIVE_SLOTS=2630
SPARE_SLOTS=8

def cdiv(a,b):return -(-a//b)

def kv_blocks(k,max_len=65536,mnbt=1024,inflight_batches=2):
    if not 1<=k<=7:raise ValueError('K must be 1..7')
    attention=cdiv(max_len,BLOCK_TOKENS)
    kda=4*(1+k)
    tail=1
    drafter=cdiv(min(2048-1+inflight_batches*mnbt,max_len),DRAFT_BLOCK_TOKENS)+1
    null=1
    return dict(attention=attention,kda=kda,tail=tail,drafter=drafter,null=null,total=attention+kda+tail+drafter+null)

def kv_bytes(k,max_len=65536):return kv_blocks(k,max_len)['total']*POOL_BLOCK_BYTES

def report(k=5,max_len=65536):
    kv=kv_bytes(k,max_len)
    freed=MTP_LAYER_BYTES+(BASE_KV_BYTES-kv)
    cost=DRAFTER_BYTES+DRAFTER_RUNTIME_ALLOWANCE+UNTESTED_MARGIN
    extra_slots=(freed-cost)//SLOT_RECORD_BYTES
    active=BASE_ACTIVE_SLOTS+extra_slots
    left=freed-cost-extra_slots*SLOT_RECORD_BYTES
    g=lambda b:round(b/GiB,3)
    return dict(K=k,max_model_len=max_len,kv_blocks=kv_blocks(k,max_len),kv_bytes=kv,kv_gib=g(kv),
        base_kv_gib=g(BASE_KV_BYTES),mtp_removed_gib=g(MTP_LAYER_BYTES),drafter_weights_gib=g(DRAFTER_BYTES),
        drafter_runtime_allowance_gib=g(DRAFTER_RUNTIME_ALLOWANCE),untested_margin_gib=g(UNTESTED_MARGIN),
        extra_slots=extra_slots,extra_slot_gib=g(extra_slots*SLOT_RECORD_BYTES),active_slots=active,
        spare_slots=SPARE_SLOTS,unallocated_remainder_mib=round(left/(1<<20),1),
        net_vs_base_gib=g(UNTESTED_MARGIN+left),
        k_step_kv_gib=g(4*POOL_BLOCK_BYTES))

if __name__=='__main__':
    a=sys.argv[1:] or ['report']
    if a[0]=='kv-bytes':print(kv_bytes(int(a[1]),int(a[2]) if len(a)>2 else 65536))
    elif a[0]=='report':print(json.dumps(report(int(a[1]) if len(a)>1 else 5),indent=1))
    else:raise SystemExit(__doc__)
