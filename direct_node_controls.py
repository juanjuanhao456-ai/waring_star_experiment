"""Node-only controls for the fixed formal G1 residual case."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,time
from pathlib import Path
import numpy as np
from completion import HankelLayout,moments,recover
from hybrid import refine,verify
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'
def decode(v):
    if isinstance(v,dict):
        if set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
        return {k:decode(x) for k,x in v.items()}
    if isinstance(v,list):return [decode(x) for x in v]
    return v
data=decode(json.loads((OUT/'case_1.json').read_text(encoding='utf-8')))
d=data['degree'];target=np.asarray(data['target']);nodes=np.asarray(data['nodes']);weights=np.asarray(data['weights']);k=data['lower_bound']
rng=np.random.default_rng(20261014)
trials=[]

def test(label,candidate):
    start=time.perf_counter()
    result=refine(d,target,candidate,max_nfev=1000)
    trials.append(dict(label=label,success=result['success'],nodes=result.get('nodes'),
                       weights=result.get('weights'),polynomial_relative=result.get('polynomial_relative'),
                       nfev=result.get('nfev'),seconds=time.perf_counter()-start))

# This extraction uses only observed coefficients in the multiplication blocks.
layout=HankelLayout(d,3)
h=moments(nodes,weights,6);h[:layout.known_count]=target
rec=recover(layout,h,k,target)
if 'nodes' in rec:test('known_only_moment_extraction',rec['nodes'])
else:trials.append(dict(label='known_only_moment_extraction',success=False,reason=rec['reason']))
top=np.argsort(-np.abs(weights))[:k]
test('top_weight_subset',nodes[top])
for j in range(3):
    sample=rng.choice(len(nodes),size=k,replace=False)
    test(f'random_old_node_subset_{j}',nodes[sample])
result=dict(case_id=data['case_id'],degree=d,R=len(weights),r=k,trials=trials)
(OUT/'node_controls_1.json').write_text(json.dumps(json_ready(result),indent=2),encoding='utf-8')
print(json.dumps([(x['label'],x['success'],x.get('polynomial_relative'),x.get('seconds')) for x in trials]))
