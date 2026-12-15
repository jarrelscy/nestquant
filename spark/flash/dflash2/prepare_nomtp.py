"""Make an MTP-free view of the FP8 backbone overlay for the DFlash2 variant.

    python3 prepare_nomtp.py /data/fp8-backbone /data/fp8-backbone-nomtp

The target model never loads layer 45 (vLLM's GLM5Next loader skips the
num_nextn_predict_layers spec layer; only the MTP speculator reads it), so the
only change needed is a weight index without layer-45 entries. The MTP routed
experts (mtp_experts-*.safetensors, 7.25 GB) are then neither required nor
read, and `fetch` can skip them. Every other file is a relative symlink into the
existing backbone, so the MTP recipe's backbone stays untouched and usable.
config.json is linked unchanged: num_nextn_predict_layers stays 1 because the
loader's layer-45 skip depends on it (layer-45 attention/shared-expert tensors
remain inside nonexpert-00003 and are skipped while reading that file).
"""
import json,os,pathlib,sys

def main(src,dst):
    src=pathlib.Path(src).resolve();dst=pathlib.Path(dst)
    if src==dst.resolve():raise SystemExit('destination must differ from the backbone')
    index=json.loads((src/'model.safetensors.index.json').read_text())
    cfg=json.loads((src/'config.json').read_text())
    text=cfg.get('text_config',cfg)
    if text.get('num_hidden_layers')!=45 or text.get('num_nextn_predict_layers')!=1:
        raise SystemExit('unexpected GLM-5.3-Flash layer counts')
    mtp=f".layers.{text['num_hidden_layers']}."
    kept={k:v for k,v in index['weight_map'].items() if mtp not in k}
    dropped=len(index['weight_map'])-len(kept)
    files=set(kept.values())
    missing=[f for f in sorted(files) if not (src/f).exists()]
    if missing:raise SystemExit(f'backbone files missing: {missing}')
    if any(f.startswith('mtp_experts') for f in files):raise SystemExit('MTP experts still referenced')
    dst.mkdir(parents=True,exist_ok=True)
    rel=os.path.relpath(src,dst.resolve())
    for entry in sorted(src.iterdir()):
        name=entry.name
        if name=='model.safetensors.index.json' or name.startswith('.') or name.startswith('mtp_experts'):continue
        link=dst/name
        if link.is_symlink() or link.exists():
            if link.is_symlink() and os.readlink(link)==f'{rel}/{name}':continue
            raise SystemExit(f'{link} exists and is not the expected link')
        link.symlink_to(f'{rel}/{name}',target_is_directory=entry.is_dir())
    out=dict(index,weight_map=kept)
    out['metadata']={'nestquant_dflash2':'layer-45 (MTP) entries removed; MTP head not loaded'}
    tmp=dst/'model.safetensors.index.json.tmp';tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(dst/'model.safetensors.index.json')
    print(json.dumps({'nomtp_backbone':str(dst),'dropped_layer45_tensors':dropped,'weight_files':len(files)}))

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit(__doc__)
    main(*sys.argv[1:])
