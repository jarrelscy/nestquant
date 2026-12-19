import torch,json
d=torch.load('/data/repack-tp1/res/rank0/L10.pt',map_location='cpu',mmap=True,weights_only=False)
print({k:(v.shape,v.dtype) if torch.is_tensor(v) else (v if not isinstance(v,list) else (len(v),sorted(set(v))[:10])) for k,v in d.items()})
j=json.load(open('/data/repack-tp1/rank0.json'));print({k:v for k,v in j.items() if k!='layers'});print(j['layers']['10'].keys() if isinstance(j['layers']['10'],dict) else j['layers']['10'])
print(json.dumps({k:v for k,v in j['layers']['10'].items() if k!='experts'}))
