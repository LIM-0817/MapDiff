"""Build shared CATH 4.2 backbone arrays. Requires NumPy."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json, hashlib
import numpy as np

root = Path(__file__).resolve().parents[1] / 'data/cath42'
raw, out = root/'raw', root/'processed'
out.mkdir(exist_ok=True)
keys = ['train','validation','test']
atoms = ['N','CA','C','O']
alphabet = 'ARNDCQEGHILKMFPSTWYV'
def load(file):
    d=json.loads((raw/file).read_text())
    return {k:d[k] for k in keys}
def save(path, obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')
def audit(d):
    return {'counts':{k:len(d[k]) for k in keys},
            'overlap':{a+'-'+b:sorted(set(d[a])&set(d[b])) for a,b in combinations(keys,2)}}
base=load('mit_splits.json')
md=load('chain_set_splits_cath_4_2.json')
report={'Ingraham':audit(base),'MapDiff':audit(md),
        'only_Ingraham':{k:sorted(set(base[k])-set(md[k])) for k in keys},
        'only_MapDiff':{k:sorted(set(md[k])-set(base[k])) for k in keys}}
wanted={name for k in keys for name in base[k]+md[k]}
assert len(wanted)==sum(map(len,base.values()))==19752
rows={}
count=0
with (raw/'chain_set.jsonl').open() as f:
    for line in f:
        r=json.loads(line)
        count+=1
        name=r['name']
        if name in wanted:
            assert name not in rows, name
            x=np.stack([np.asarray(r['coords'][a],np.float32) for a in atoms],axis=1)
            assert x.shape==(len(r['seq']),4,3), name
            rows[name]=(r['seq'],x,r['CATH'],r['num_chains'])
assert wanted==rows.keys(), sorted(wanted-rows.keys())[:40]
report['raw_records']=count
report['atoms']=atoms
report['alphabet']=alphabet
report['processed']={}
for label,d in [('ingraham',base),('mapdiff',md)]:
    save(out/(label+'.json'),d)
    for k,names in d.items():
        if label=='mapdiff' and names==base[k]: continue
        dest=out/(k if label=='ingraham' else 'mapdiff_'+k)
        dest.mkdir(exist_ok=True)
        coords=np.concatenate([rows[n][1] for n in names])
        atom_mask=np.isfinite(coords).all(-1)
        coords[~atom_mask]=0
        seq=''.join(rows[n][0] for n in names)
        ids=np.fromiter((alphabet.find(a) for a in seq),np.int8)
        valid=atom_mask.all(-1)&(ids>=0)
        offsets=np.cumsum([0]+[len(rows[n][0]) for n in names])
        arrays=dict(coords=coords,atom_mask=atom_mask,tokens=ids,valid=valid,offsets=offsets)
        for key,x in arrays.items():
            np.save(dest/key,x)
            assert np.array_equal(np.load(dest/(key+'.npy'),mmap_mode='r'),x)
        with (dest/'chains.jsonl').open('w') as f:
            for i,n in enumerate(names):
                s,_,c,m=rows[n]
                f.write(json.dumps(dict(name=n,seq=s,CATH=c,num_chains=m))+'\n')
        totals=np.add.reduceat(valid,offsets[:-1])
        report['processed'][dest.name]=dict(chains=len(names),positions=len(seq),
            usable=int(valid.sum()),invalid=int((~valid).sum()),
            nonstandard=dict(Counter(a for a in seq if a not in alphabet)),
            empty=[n for n,v in zip(names,totals) if not v])
for field,fn in [('sequence',lambda n: rows[n][0]),('topology',lambda n: rows[n][2])]:
    groups={k:set(v for n in names for v in ([fn(n)] if field=='sequence' else fn(n))) for k,names in base.items()}
    report[field+'_overlap_counts']={a+'-'+b:len(groups[a]&groups[b]) for a,b in combinations(keys,2)}
val_seqs={rows[n][0] for n in base['validation']}
duplicates={n:[v for v in base['validation'] if rows[v][0]==rows[n][0]]
            for n in base['test'] if rows[n][0] in val_seqs}
report['test_matches_validation']=duplicates
common=set(md['test'])-set(md['train'])-set(duplicates)
idx=[i for i,n in enumerate(base['test']) if n in common]
report['common_clean_test_size']=len(idx)
save(out/'common_clean_test.json',dict(test_indices=idx, names=[base['test'][i] for i in idx]))
report['sha256']={}
for name in ['mit_splits.json','chain_set_splits_cath_4_2.json','chain_set.jsonl']:
    h=hashlib.sha256()
    with (raw/name).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    report['sha256'][name]=h.hexdigest()
save(root/'audit.json',report)
print(json.dumps(report['processed']))
