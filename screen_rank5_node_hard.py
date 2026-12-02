"""Cheap observed-coefficient direct-node screen for rank-five quartics."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from hybrid import refine
from run_experiment import json_ready

OUT=Path(__file__).resolve().parent/'results'/'exclusive_star_v1'
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v
cases=decode(json.loads((OUT/'quartic_rank5_manifest.json').read_text()))
rows=[]
for case in cases:
 if case['known_only_success']:continue
 i=case['index'];target=np.asarray(case['target'])
 rng=np.random.default_rng(20261200+i)
 success=0;best=float('inf')
 for j in range(20):
  fit=refine(4,target,rng.uniform(-1.25,1.25,(5,2)),max_nfev=600)
  success+=bool(fit['success'])
  best=min(best,fit['polynomial_relative'])
 rows.append(dict(index=i,success=success,best_error=best))
(OUT/'quartic_rank5_node_prescreen.json').write_text(json.dumps(json_ready(rows),indent=2),encoding='utf-8')
print(json.dumps(dict(total=len(rows),zero_success=[x['index'] for x in rows if x['success']==0],
                      rows=[(x['index'],x['success']) for x in rows])),flush=True)
