import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time
from pathlib import Path
import numpy as np
from hybrid import refine,verify
from run_hybrid_experiment import decode
from run_experiment import json_ready
root=Path(__file__).resolve().parent
out=root/'results'/'hybrid_v2'
rows=[]
for i in (4,8,15,19):
 case=decode(json.loads((root/'results'/'hybrid_v1'/f'screen_{i:03d}.json').read_text()))
 target=np.array(case['target']);n=np.array(case['original_nodes']);w=np.array(case['original_weights']);d=case['degree'];lb=case['summary']['lower_bound'];initial=len(w);steps=[];t=time.perf_counter()
 for k in range(len(w)-1,lb-1,-1):
  trials=[];success=None
  for removed in np.argsort(abs(w)):
   fit=refine(d,target,np.delete(n,removed,axis=0));trials.append(dict(removed=int(removed),result=fit))
   if fit['success']:success=fit;break
  steps.append(dict(target=k,trials=trials))
  if success is None:break
  n,w=success['nodes'],success['weights']
 row=dict(index=i,initial=initial,final=len(w),seconds=time.perf_counter()-t,validation=verify(d,target,n,w),nodes=n,weights=w,steps=steps)
 (out/f'previous_delete_control_{i:03d}.json').write_text(json.dumps(json_ready(row),indent=2),encoding='utf-8')
 rows.append({k:row[k] for k in ('index','initial','final','seconds','validation')});print(json.dumps(rows[-1]),flush=True)
(out/'previous_delete_summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
