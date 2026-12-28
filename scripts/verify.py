"""Recheck exact matches, split integrity, and optionally local adapter changes."""
import json, pathlib, hashlib, re
from collections import Counter
R=pathlib.Path(__file__).resolve().parents[1]
labels=['部署','检索','微调','评测']
queries=set()
for s,n in zip(('train','valid','test'),(192,16,32)):
    ds=[json.loads(x)['messages'] for x in (R/f'datasets/{s}.jsonl').read_text().splitlines()]
    assert len(ds)==n
    for m in ds:
        q=m[1]['content']
        assert q not in queries and m[2]['content'] in labels
        queries.add(q)
for name in ('qwen','minicpm','lora'):
    res=json.loads((R/f'results/{name}.json').read_text())
    cases=res['cases']
    assert len(cases)==len(ds)
    for c,m in zip(cases,ds):
        assert (c['query'],c['label'])==(m[1]['content'],m[2]['content'])
        assert c['correct']==(c['label']==c['output'])
    hits=Counter(c['label'] for c in cases if c['correct'])
    assert sum(hits.values())==res['hits']
    print(name, res['hits'],[hits[l] for l in labels], 'valid format',sum(c['output'] in labels for c in cases))
if (R/'adapters').exists():
    import numpy as np
    from safetensors.numpy import load_file
    a,b,c=[R/'adapters'/f for f in ('0000048_adapters.safetensors','0000096_adapters.safetensors','adapters.safetensors')]
    x,y=load_file(str(a)),load_file(str(b))
    assert x.keys()==y.keys() and b.read_bytes()==c.read_bytes()
    changed=sum(not np.array_equal(x[k],y[k]) for k in x)
    assert changed and all(np.isfinite(v).all() for v in y.values())
    print('updated tensors',changed,'/',len(x),'parameters',sum(v.size for v in y.values()))
    for p in (a,c): print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
