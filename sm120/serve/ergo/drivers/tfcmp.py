"""compare tfgate dumps: A vs B -> mean dNLL of the reference token (positions where both have it in top-20) +- SE,
|d top1 logprob| distribution, top-1 token agreement. python tfcmp.py A.json B.json"""
import json, sys, math
A, B = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
d, dt, agree, n = [], [], 0, 0
for x, y in zip(A["rows"], B["rows"]):
    n += 1
    if x["ref_lp"] is not None and y["ref_lp"] is not None:
        d.append(-(y["ref_lp"]) - (-(x["ref_lp"])))
    dt.append(abs(x["top1"] - y["top1"]))
    tx = max(x["tops"], key=x["tops"].get); ty = max(y["tops"], key=y["tops"].get); agree += tx == ty
m = sum(d) / len(d); se = (sum((v - m) ** 2 for v in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5
s = sorted(dt); q = lambda f: s[min(len(s) - 1, int(f * len(s)))]
print(json.dumps(dict(A=A["config"], B=B["config"], n=n, n_ref=len(d), dNLL_B_minus_A=round(m, 5), se=round(se, 5),
                      mean_abs_dref=round(sum(abs(v) for v in d) / len(d), 5), top1_agree=round(agree / n, 4),
                      dtop1_median=round(q(0.5), 5), dtop1_p90=round(q(0.9), 5), dtop1_max=round(s[-1], 5),
                      bit_identical=sum(1 for x, y in zip(A["rows"], B["rows"]) if x["tops"] == y["tops"]))))
