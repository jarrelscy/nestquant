"""Correctness of the small-M kernels on real weights (BRIEF rule 1).

For every decode op shape, over several layers and M in {1, 6, 8}: compare the current torch
output (cuBLAS, BF16 out) and the new kernel output against an fp64 reference computed from the
same BF16 inputs. Pass = new max/mean abs error <= old (within one bf16 ulp tie noise is
reported, not hidden).

Weights: target backbone /data/fp8-backbone-nomtp (FP8 block tensors dequantized to BF16 exactly
like model.py _dequant_fp8_block), drafter /data/dflash2/model.safetensors.
Activations: --act file (dict name -> [M,K] tensor captured from the model) if given; otherwise
token embeddings of a fixed text (real rows of embed_tokens, RMS-normalised like the layer
input) for K=4096 ops and heavy-tailed synthetic rows for other K.
"""
import sys, os, json, argparse, torch
from safetensors import safe_open
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smallm

BB = '/data/fp8-backbone-nomtp'
DR = '/data/dflash2/model.safetensors'
P = 'model.language_model.layers.%d.'


class Ckpt:
    def __init__(s, d):
        s.d = d
        s.map = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']
        s.h = {}

    def get(s, name):
        f = s.map[name]
        if f not in s.h:
            s.h[f] = safe_open(os.path.join(s.d, f), 'pt', device='cpu')
        return s.h[f].get_tensor(name)

    def bf16(s, name):
        w = s.get(name + '.weight')
        if w.dtype == torch.float8_e4m3fn:
            sc = s.get(name + '.weight_scale_inv').float()
            n, k = w.shape
            bn, bk = -(-n // sc.shape[0]), -(-k // sc.shape[1])
            bn = bk = 128
            sf = sc.repeat_interleave(bn, 0)[:n].repeat_interleave(bk, 1)[:, :k]
            w = (w.float() * sf).bfloat16()
        return w.cuda()


def acts(ck, K, M, seed, emb_rows):
    g = torch.Generator().manual_seed(seed)
    if K == 4096 and emb_rows is not None:
        idx = torch.randint(0, emb_rows.shape[0], (M,), generator=g)
        x = emb_rows[idx].float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    else:
        x = torch.distributions.StudentT(3.0).sample((M, K)) * 0.5
    return x.bfloat16().cuda()


def stats(out, ref):
    e = (out.double() - ref).abs()
    return e.max().item(), e.mean().item(), (e.max() / ref.abs().max().clamp_min(1e-30)).item()


def run_nk(name, w, x, rows, out_fp32=False):
    ref = x.double() @ w.double().T
    if out_fp32:
        old = torch.mm(x.float(), w.t().contiguous().float())  # current indexer path (fp32 cuBLAS)
    else:
        old = torch.nn.functional.linear(x, w)
    new = smallm.nk(x, w, out_fp32=out_fp32)
    torch.cuda.synchronize()
    a, b = stats(old, ref), stats(new, ref)
    same = (old == new).float().mean().item()
    rows.append((name, x.shape[0], a, b, same))


def run_kn(name, w, x, rows):
    # x [B,M,K], w [B,K,N]
    ref = torch.bmm(x.double(), w.double())
    old = torch.empty(x.shape[0], x.shape[1], w.shape[2], device='cuda', dtype=w.dtype)
    torch.bmm(x, w, out=old)
    new = torch.empty_like(old)
    smallm.kn_out(x, w, new)
    torch.cuda.synchronize()
    a, b = stats(old, ref), stats(new, ref)
    rows.append((name, x.shape[1], a, b, (old == new).float().mean().item()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='3,7,19,31,43')  # MLA layers; KDA/MoE use neighbours
    ap.add_argument('--M', default='1,6,8')
    ap.add_argument('--act', default='')
    a = ap.parse_args()
    smallm.ext()
    ck = Ckpt(BB)
    emb = ck.get('model.language_model.embed_tokens.weight')
    emb_rows = emb[torch.arange(1000, 150000, 997)].clone()
    del emb
    Ms = [int(v) for v in a.M.split(',')]
    rows = []
    for L in [int(v) for v in a.layers.split(',')]:
        p = P % L
        q_a = ck.bf16(p + 'self_attn.q_a_proj'); kv_a = ck.bf16(p + 'self_attn.kv_a_proj_with_mqa')
        mats = {
            'mla.fused_qkv_a': torch.cat([q_a, kv_a]),
            'mla.q_b': ck.bf16(p + 'self_attn.q_b_proj'),
            'mla.o_proj': ck.bf16(p + 'self_attn.o_proj'),
            'idx.wq_b': ck.bf16(p + 'self_attn.indexer.wq_b'),
            'idx.wk_weights': torch.cat([ck.bf16(p + 'self_attn.indexer.wk'), ck.bf16(p + 'self_attn.indexer.weights_proj')]),
            'idx.kpool_gate': ck.get(p + 'self_attn.indexer.index_kpool_compress_gate').cuda(),
            'moe.gate': ck.bf16(p + 'mlp.gate'),
        }
        pk = P % (L + 1)  # KDA layer
        mats['kda.bfg_a'] = torch.cat([ck.bf16(pk + 'self_attn.b_proj'), ck.bf16(pk + 'self_attn.f_a_proj'), ck.bf16(pk + 'self_attn.g_a_proj')])
        mats['kda.f_b'] = ck.bf16(pk + 'self_attn.f_b_proj')
        mats['kda.g_b'] = ck.bf16(pk + 'self_attn.g_b_proj')
        kvb = ck.bf16(p + 'self_attn.kv_b_proj')  # [64*(256+256), 512]
        kvb = kvb.view(64, 512, 512)  # [head, nope|v, lora]
        W_UK_T = kvb[:, :256, :].contiguous()                 # (N heads, P=256, L=512)
        W_UV = kvb[:, 256:, :].transpose(1, 2).contiguous()  # (N heads, L=512, V=256)
        for M in Ms:
            for i, (nm, w) in enumerate(mats.items()):
                x = acts(ck, w.shape[1], M, 1000 * L + 10 * M + i, emb_rows)
                run_nk('%s L%d' % (nm, L), w.contiguous(), x, rows)
            w32 = mats['idx.wk_weights'][128:].contiguous()
            run_nk('idx.weights_fp32 L%d' % L, w32, acts(ck, 4096, M, 7 + L + M, emb_rows), rows, out_fp32=True)
            q = acts(ck, 64 * 256, M, 99 + L + M, None).view(M, 64, 256).transpose(0, 1)  # (64, M, 256) strided view
            run_kn('mla.bmm_uk L%d' % L, W_UK_T, q, rows)
            c = acts(ck, 64 * 512, M, 77 + L + M, None).view(M, 64, 512).transpose(0, 1)
            run_kn('mla.bmm_uv L%d' % L, W_UV, c, rows)
        del mats, kvb, W_UK_T, W_UV
        torch.cuda.empty_cache()
    # drafter (all 5 layers)
    f = safe_open(DR, 'pt', device='cpu')
    dm = {'drf.fc': [f.get_tensor('fc.weight')]}
    for l in range(5):
        g = lambda n: f.get_tensor('layers.%d.%s.weight' % (l, n))
        dm.setdefault('drf.qkv', []).append(torch.cat([g('self_attn.q_proj'), g('self_attn.k_proj'), g('self_attn.v_proj')]))
        dm.setdefault('drf.o_proj', []).append(g('self_attn.o_proj'))
        dm.setdefault('drf.gate_up', []).append(torch.cat([g('mlp.gate_proj'), g('mlp.up_proj')]))
        dm.setdefault('drf.down', []).append(g('mlp.down_proj'))
        dm.setdefault('drf.kproj', []).append(g('attention_conv.kernel_projection'))
    for nm, ws in dm.items():
        for l, w in enumerate(ws):
            w = w.cuda().contiguous()
            for M in Ms:
                run_nk('%s l%d' % (nm, l), w, acts(ck, w.shape[1], M, 5 + l + M, emb_rows), rows)
            del w
    # report
    worse = wmax = wmean = 0
    agg = {}
    print('%-24s %2s %10s %10s | %10s %10s | %6s %s' % ('op', 'M', 'old_max', 'old_mean', 'new_max', 'new_mean', 'bitid', 'verdict'))
    for nm, M, o, n, same in rows:
        okmax, okmean = n[0] <= o[0], n[1] <= o[1]
        ok = okmax and okmean
        worse += not ok
        wmax += not okmax; wmean += not okmean
        op = nm.split(' ')[0]
        A = agg.setdefault((op, M), [0, 0, 0, 0, 0, 0])
        A[0] = max(A[0], o[0]); A[1] += o[1]; A[2] = max(A[2], n[0]); A[3] += n[1]; A[4] += same; A[5] += 1
        print('%-24s %2d %10.4e %10.4e | %10.4e %10.4e | %7.5f %s' % (nm, M, o[0], o[1], n[0], n[1], same, 'ok' if ok else ('WORSE-max' if not okmax else '') + ('WORSE-mean' if not okmean else '')))
    print('\nSUMMARY per op (max over layers of max-abs; mean of mean-abs; mean bit-identical fraction)')
    for (op, M), A in sorted(agg.items()):
        k = A[5]
        print('%-18s M=%d  old max %.3e mean %.3e | new max %.3e mean %.3e | bitid %.5f  n=%d' % (op, M, A[0], A[1] / k, A[2], A[3] / k, A[4] / k, k))
    print('cases where new is worse than old (max or mean):', worse, 'of', len(rows), '| max worse:', wmax, '| mean worse:', wmean)


if __name__ == '__main__':
    main()
