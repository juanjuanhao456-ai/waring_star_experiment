"""Fixed-count independent node-only starts for the same 9-to-4 sample."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,time
from pathlib import Path
import numpy as np
from hybrid import refine
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v
data=decode(json.loads((OUT/'case_3.json').read_text()))
d=data['degree'];target=np.asarray(data['target']);nodes=np.asarray(data['nodes']);weights=np.asarray(data['weights']);k=data['lower_bound']
rng=np.random.default_rng(20261019)
trials=[]
def trial(label,candidate):
 start=time.perf_counter();result=refine(d,target,candidate,max_nfev=1000)
 trials.append(dict(label=label,success=result['success'],polynomial_relative=result.get('polynomial_relative'),
                    moment_absolute=result.get('moment_absolute'),nodes=result.get('nodes'),weights=result.get('weights'),
                    nfev=result.get('nfev'),seconds=time.perf_counter()-start))
trial('top_four_old_weights',nodes[np.argsort(-np.abs(weights))[:k]])
for j in range(12):
 selection=rng.choice(len(nodes),size=k,replace=False)
 trial(f'random_old_subset_{j}',nodes[selection])
low=nodes.real.min(axis=0);high=nodes.real.max(axis=0)
for j in range(12):
 trial(f'uniform_node_box_{j}',rng.uniform(low,high,size=(k,2)))
result=dict(case_id=data['case_id'],R=len(weights),r=k,seed=20261019,
            old_subset_count=12,uniform_count=12,trials=trials)
(OUT/'node_multistart_3.json').write_text(json.dumps(json_ready(result),indent=2),encoding='utf-8')
print(json.dumps(dict(top=trials[0]['success'],old_subset_success=sum(x['success'] for x in trials[1:13]),
                      uniform_success=sum(x['success'] for x in trials[13:]),
                      best_error=min(x['polynomial_relative'] for x in trials))))
