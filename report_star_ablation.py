"""Recheck accepted decompositions at high precision and summarize ablation."""
import json
from pathlib import Path
import mpmath as mp
from completion import indices

ROOT=Path(__file__).resolve().parent
mp.mp.dps=60

def dec(x):
    if isinstance(x,dict) and set(x)=={'real','imag'}:
        return mp.mpc(str(x['real']),str(x['imag']))
    return mp.mpc(str(x))

def error(row,item):
    d=row['degree'];target=[dec(x) for x in row['target']]
    nodes=[[dec(x) for x in pair] for pair in item['nodes']]
    weights=[dec(x) for x in item['weights']]
    reconstructed=[]
    multipliers=[]
    for j,k in indices(d):
        reconstructed.append(sum(w*(n[0]**j)*(n[1]**k) for n,w in zip(nodes,weights)))
        multipliers.append(mp.factorial(d)/(mp.factorial(d-j-k)*mp.factorial(j)*mp.factorial(k)))
    absolute=mp.sqrt(sum(abs(a-b)**2 for a,b in zip(reconstructed,target)))
    relative=mp.sqrt(sum(abs(c*(a-b))**2 for a,b,c in zip(reconstructed,target,multipliers)))/mp.sqrt(sum(abs(c*b)**2 for b,c in zip(target,multipliers)))
    return float(absolute),float(relative)

summaries=[]
for folder in ('star_ablation_v1','star_ablation_lb_v1'):
    path=ROOT/'results'/folder
    cases=[];verified=0
    for file in sorted(path.glob('*.json')):
        if file.name in ('config.json','summary.json','analysis.json'):
            continue
        row=json.loads(file.read_text(encoding='utf-8'))
        expected=[dec(x) for x in row['target']]
        for snapshot in row['snapshots'].values():
            if any(dec(a)!=b for a,b in zip(snapshot[:row['known_count']],expected)):
                raise AssertionError((file.name,'observed moments changed'))
        no_change=[];projection=[];random=[];random_first=[]
        for item in row['evaluations']:
            if not item['success']:
                continue
            absolute,relative=error(row,item)
            if absolute>1e-8 or relative>1e-8:
                raise AssertionError((file.name,item['label'],item['step'],absolute,relative))
            verified+=1
            item_summary=dict(label=item['label'],step=item['step'],absolute=absolute,relative=relative)
            (no_change if item['step']==0 else projection if item['label']=='projection' else random).append(item_summary)
            if item['label']=='random_0':random_first.append(item_summary)
        cases.append(dict(group=row['group'],index=row['index'],R=row['original_terms'],k=row['target_terms'],
                          no_change=bool(no_change),projection_after=bool(projection),random_after=bool(random),
                          random_first_after=bool(random_first),
                          no_change_hits=no_change,projection_hits=projection,random_hits=random))
    counts=dict(cases=len(cases),no_change=sum(c['no_change'] for c in cases),
                projection_extra=sum(not c['no_change'] and c['projection_after'] for c in cases),
                random_extra=sum(not c['no_change'] and c['random_after'] for c in cases),
                random_first_extra=sum(not c['no_change'] and c['random_first_after'] for c in cases),
                all_projection=sum(c['projection_after'] for c in cases),
                all_random=sum(c['random_after'] for c in cases),
                accepted_rechecked_60_digits=verified)
    analysis=dict(counts=counts,cases=cases)
    (path/'analysis.json').write_text(json.dumps(analysis,indent=2),encoding='utf-8')
    summaries.append(dict(folder=folder,**counts))
print(json.dumps(summaries,indent=2))
