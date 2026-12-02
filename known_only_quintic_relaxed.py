"""Relaxed known-moment pencil for near-colliding five-node quintics."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from completion import HankelLayout
from hybrid import refine
from run_experiment import json_ready

OUT=Path(__file__).resolve().parent/'results'/'exclusive_star_v1'
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v
rows=decode(json.loads((OUT/'quintic_rank5_manifest.json').read_text()))
layout=HankelLayout(5,3)
out=[]
for i in (6,14):
 target=np.asarray(rows[i]['target']).real
 h=np.zeros(len(layout.extended));h[:layout.known_count]=target
 H=layout.matrix(h);H0=H[:layout.interior_count,:layout.interior_count]
 _,_,pivots=qr(H0,pivoting=True,mode='economic')
 best=None
 for selected in (pivots[:5],np.arange(5),np.array([0,1,2,3,5]),np.array([0,1,2,4,5])):
  basis=[layout.basis[j] for j in selected]
  block=H0[np.ix_(selected,selected)]
  cond=np.linalg.cond(block)
  try:
   shifts=[]
   for shift in ((1,0),(0,1)):
    shifts.append(np.asarray([[h[layout.lookup[(a[0]+b[0]+shift[0],a[1]+b[1]+shift[1])]] for b in basis] for a in basis]))
   My,Mz=[np.linalg.solve(block,S) for S in shifts]
   for mix in (np.sqrt(2),-np.sqrt(3),.317):
    _,eigenvectors=np.linalg.eig(My+mix*Mz)
    y=np.linalg.solve(eigenvectors,My@eigenvectors)
    z=np.linalg.solve(eigenvectors,Mz@eigenvectors)
    nodes=np.column_stack((np.diag(y),np.diag(z)))
    if np.max(abs(nodes.imag))>1e-4:continue
    fit=refine(5,target,nodes.real,max_nfev=3000)
    result=dict(index=i,basis=selected,condition=cond,mix=mix,
                success=bool(fit['success']),error=fit['polynomial_relative'],
                nodes=fit['nodes'] if fit['success'] else None,
                weights=fit['weights'] if fit['success'] else None)
    if best is None or result['error']<best['error']:best=result
  except Exception:pass
 out.append(best or dict(index=i,success=False,reason='no_candidate'))
(OUT/'known_only_quintic_relaxed.json').write_text(json.dumps(json_ready(out),indent=2),encoding='utf-8')
print(json.dumps([(x['index'],x['success'],x.get('error'),x.get('condition')) for x in out]))
