import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import sys,json,time,subprocess
from pathlib import Path
import numpy as np
from run_experiment import json_ready
from run_hybrid_experiment import decode
from hybrid import verify,refine,attempt_reduction
from completion import moments,catalecticant_diagnostics
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'hybrid_v2'
OUT.mkdir(exist_ok=True)
def save(name,data): (OUT/name).write_text(json.dumps(json_ready(data),indent=2),encoding='utf-8')
def child(i):
 from ternary_waring.polynomial import TernaryHomogeneousPolynomial
 from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
 d,r=[(3,3),(3,4),(4,3),(4,4)][i%4]
 rng=np.random.default_rng(314159+i); nodes=rng.uniform(-.9,.9,(r,2)); weights=rng.uniform(.4,1.5,r)
 if i%3==2: weights[0]*=-1
 target=moments(nodes,weights,d); lb,diag=catalecticant_diagnostics(target,d)
 poly=TernaryHomogeneousPolynomial.from_normalized_vector(d,target.real)
 t=time.perf_counter()
 sol=solve_double_vandermonde_auto_mn(poly,4,4,n_starts=8,seed=271828+i,residual_tol=1e-8,optimizer_gtol=1e-8,rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
 nn=np.array([(sol.b[p],sol.c[q]) for p,q in sol.support]); ww=np.array([sol.Gamma[p,q] for p,q in sol.support])
 check=verify(d,target,nn,ww)
 row=dict(index=i,degree=d,planted_terms=r,lower_bound=lb,original_success=bool(sol.success and check['success']),original_terms=len(ww),baseline_seconds=time.perf_counter()-t,validation=check)
 save(f'baseline_{i:03d}.json',dict(summary=row,target=target,nodes=nn,weights=ww,lower_bound_diagnostics=diag))
 print(json.dumps(row),flush=True)
def extensions(i):
 data=decode(json.loads((OUT/f'baseline_{i:03d}.json').read_text()));row=data['summary'];d=row['degree'];target=np.array(data['target']);nn=np.array(data['nodes']);ww=np.array(data['weights']);lb=row['lower_bound']
 if not row['original_success'] or len(ww)<=lb:return
 # Independent arms start from the exact same verified decomposition.
 arms={}
 for mode in ('hybrid','delete_vp'):
  n,w=nn.copy(),ww.copy(); stages=[];t=time.perf_counter()
  for k in range(len(w)-1,lb-1,-1):
   if mode=='hybrid':
    step=attempt_reduction(d,target,n,w,k,seed=161803+i)
   else:
    trials=[];step={'success':False}
    for removed in np.argsort(np.abs(w)):
     fit=refine(d,target,np.delete(n,removed,axis=0));trials.append(dict(removed=int(removed),fit=fit))
     if fit['success']:
      step=dict(success=True,nodes=fit['nodes'],weights=fit['weights']);break
    step.update(target=k,trials=trials)
   stages.append(step)
   if not step['success']:break
   n,w=np.array(step['nodes']),np.array(step['weights'])
  arms[mode]=dict(final_terms=len(w),reduced=len(w)<len(ww),seconds=time.perf_counter()-t,nodes=n,weights=w,validation=verify(d,target,n,w),stages=stages)
 save(f'arms_{i:03d}.json',arms)
 print(json.dumps({mode:{k:a[k] for k in ('final_terms','reduced','seconds')} for mode,a in arms.items()}),flush=True)
def run():
 save('config.json',dict(cases=24,max_m=4,max_n=4,n_starts=8,gtol=1e-8,adaptive=True,guided=True,baseline_timeout_seconds=120,extension_timeout_seconds=120,description='same 24 previous cases; independent hybrid and direct deletion VP arms; not equal compute budgets'))
 rows=[]
 for i in range(24):
  f=OUT/f'baseline_{i:03d}.json'
  if not f.exists():
   try:
    p=subprocess.run([sys.executable,'-B',__file__,'case',str(i)],capture_output=True,text=True,timeout=120,check=True)
   except Exception as e:
    row=dict(index=i,status=type(e).__name__,detail=str(e));rows.append(row);save('summary.json',rows);print(json.dumps(row),flush=True);continue
  row=json.loads(f.read_text())['summary'];rows.append(row);save('summary.json',rows);print(json.dumps(row),flush=True)
  if row['original_success'] and row['original_terms']>row['lower_bound'] and not (OUT/f'arms_{i:03d}.json').exists():
   try:
    p=subprocess.run([sys.executable,'-B',__file__,'extend',str(i)],capture_output=True,text=True,timeout=120,check=True);print(p.stdout,flush=True)
   except Exception as e:save(f'extension_error_{i:03d}.json',dict(error=type(e).__name__,detail=str(e)))
if __name__=='__main__':
 if len(sys.argv)>1:
  (child if sys.argv[1]=='case' else extensions)(int(sys.argv[2]))
 else:run()
