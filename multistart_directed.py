"""Paired random-star vs rank-tail-optimized-star trial on fixed saved cases."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from completion import HankelLayout,indices,moments,recover
from hybrid import refine
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v

def run(index):
 data=decode(json.loads((OUT/f'case_{index}.json').read_text()))
 d=data['degree'];target=np.asarray(data['target']).real;nodes=np.asarray(data['nodes']);weights=np.asarray(data['weights']);k=data['lower_bound']
 t=4 if d==5 else 3
 layout=HankelLayout(d,t)
 h0=moments(nodes,weights,2*t).real;h0[:layout.known_count]=target
 base=h0[layout.known_count:].copy();scale=np.maximum(1.,np.abs(base))
 flat=layout.entry.ravel();normalizer=max(float(np.linalg.norm(layout.matrix(h0))**2),1.)
 def loss(z):
  h=h0.copy();h[layout.known_count:]=base+scale*z
  H=layout.matrix(h);u,s,vh=np.linalg.svd(H,full_matrices=False)
  residue=H-(u[:,:k]*s[:k])@vh[:k,:]
  obj=.5*float(np.sum(residue**2))/normalizer
  g=np.bincount(flat,weights=residue.ravel(),minlength=len(h))[layout.known_count:]*scale/normalizer
  return obj,g
 def evaluate(z):
  h=h0.copy();h[layout.known_count:]=base+scale*z
  rec=recover(layout,h,k,target)
  result=dict(recovery_reason=rec['reason'],recovery_error=rec.get('polynomial_relative_error'),rank_objective=loss(z)[0],success=False)
  if 'nodes' in rec:
   fit=refine(d,target,rec['nodes'],max_nfev=1000)
   result.update(success=bool(fit['success']),polynomial_relative=fit.get('polynomial_relative'),
                 moment_absolute=fit.get('moment_absolute'),nodes=fit.get('nodes'),weights=fit.get('weights'),nfev=fit.get('nfev'))
  return result
 rng=np.random.default_rng(20261016+index)
 trials=[]
 for j in range(24):
  sigma=(.03,.1,.3,1.)[j//6]
  z0=rng.normal(0,sigma,size=len(base))
  started=time.perf_counter()
  before=evaluate(z0)
  fit=minimize(loss,z0,jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-15,gtol=1e-12,maxls=30))
  after=evaluate(fit.x)
  trials.append(dict(index=j,sigma=sigma,star_distance_before=float(np.linalg.norm(scale*z0)),
                     star_distance_after=float(np.linalg.norm(scale*fit.x)),
                     optimizer_nfev=int(fit.nfev),seconds=time.perf_counter()-started,
                     before=before,after=after))
  print(json.dumps(dict(case=index,start=j,before=before['success'],after=after['success'],
       objective_before=before['rank_objective'],objective_after=after['rank_objective'])),flush=True)
 result=dict(index=index,case_id=data['case_id'],R=len(weights),r=k,order=t,
             seed=20261016+index,scale_levels=[.03,.1,.3,1.],starts_per_scale=6,
             trials=trials)
 (OUT/f'multistart_{index}.json').write_text(json.dumps(json_ready(result),indent=2),encoding='utf-8')
 print(json.dumps(dict(case=index,random_success=sum(a['before']['success'] for a in trials),
                      directed_success=sum(a['after']['success'] for a in trials),
                      directed_only=sum(a['after']['success'] and not a['before']['success'] for a in trials))),flush=True)

if __name__=='__main__':run(int(sys.argv[1]))
