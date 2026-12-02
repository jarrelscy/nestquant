"""T40: copy every non-routed-expert tensor of Amazon-FMR/Ergo (local MXFP4 snapshot) into
/pool/jarrelscy/models/Ergo-nonexpert (same shard names, same dtypes: BF16 matrices, F32 norms / embeddings / router
bias / expert_output_norm.scale; nothing outside the routed experts is quantized in the source, so this IS the BF16
non-expert set), plus configs + tokenizer.  Dropped: layers.L.feed_forward.{up_proj, up_proj_scale, down_proj,
down_proj_scale} (the NestQuant artifact replaces them).  Raw byte copy, chunked; sha256 per output file in
nonexpert_manifest.json; model.safetensors.index.json rewritten.  Idempotent (.done markers)."""
import hashlib, json, os, shutil, struct, sys
SRC = "/pool/jarrelscy/models/Ergo-mxfp4"
OUT = "/pool/jarrelscy/models/Ergo-nonexpert"
DROP = (".feed_forward.up_proj", ".feed_forward.up_proj_scale", ".feed_forward.down_proj", ".feed_forward.down_proj_scale")


def is_expert(k):
    return any(k.endswith(d) for d in DROP)


os.makedirs(OUT, exist_ok=True)
idx = json.load(open(f"{SRC}/model.safetensors.index.json"))
wmap, man = {}, {}
for fn in sorted(set(idx["weight_map"].values())):
    with open(f"{SRC}/{fn}", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {"format": "pt"})
    keep = sorted(((k, v) for k, v in h.items() if not is_expert(k)), key=lambda kv: kv[1]["data_offsets"][0])
    if not keep:
        continue
    for k, _ in keep:
        wmap[k] = fn
    out = f"{OUT}/{fn}"
    if os.path.exists(out + ".done"):
        man[fn] = json.load(open(out + ".done")); continue
    hdr, off = {}, 0
    for k, v in keep:
        nb = v["data_offsets"][1] - v["data_offsets"][0]
        hdr[k] = dict(dtype=v["dtype"], shape=v["shape"], data_offsets=[off, off + nb]); off += nb
    hdr["__metadata__"] = meta
    hb = json.dumps(hdr).encode(); hb += b" " * (-len(hb) % 8)
    hs = hashlib.sha256()
    with open(f"{SRC}/{fn}", "rb") as fi, open(out + ".part", "wb") as fo:
        for blk in (struct.pack("<Q", len(hb)), hb):
            fo.write(blk); hs.update(blk)
        for k, v in keep:
            a, b = v["data_offsets"]
            fi.seek(8 + n + a)
            left = b - a
            while left:
                c = fi.read(min(left, 64 << 20)); fo.write(c); hs.update(c); left -= len(c)
        fo.flush(); os.fsync(fo.fileno())
        for fd in (fi.fileno(), fo.fileno()):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
    os.replace(out + ".part", out)
    rec = dict(sha256=hs.hexdigest(), bytes=os.path.getsize(out), tensors=len(keep))
    json.dump(rec, open(out + ".done", "w")); man[fn] = rec
    print(fn, rec, flush=True)
json.dump(dict(metadata=dict(total_size=sum(v["bytes"] for v in man.values())), weight_map=wmap),
          open(f"{OUT}/model.safetensors.index.json", "w"), indent=2)
for f in ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
          "README.md", "LICENSE.md"):
    if os.path.exists(f"{SRC}/{f}"):
        shutil.copy2(f"{SRC}/{f}", f"{OUT}/{f}")
json.dump(dict(source="Amazon-FMR/Ergo (MXFP4 release, local snapshot " + SRC + ")", dropped=list(DROP),
               note="all tensors except the MXFP4 routed experts, byte-identical to the source (BF16 / F32)",
               files=man), open(f"{OUT}/nonexpert_manifest.json", "w"), indent=1)
print("done", len(man), "files", sum(v["bytes"] for v in man.values()) / 1e9, "GB", flush=True)
