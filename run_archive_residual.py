import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,time,subprocess
from pathlib import Path
import numpy as np
from hybrid import verify,refine,attempt_reduction
from completion import catalecticant_diagnostics
from run_experiment import json_ready
R=Path(__file__).resolve().parent;O=R/'results'/'archive_residual_v1';O.mkdir(exist_ok=True)
archive=R/'data'/'reference'/'general-waring-results.csv'
with archive.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
selected=[r for r in rows if r['success'].lower()=='true' and r['planted_term_count'] and int(r['recovered_nnz'])>int(r['planted_term_count'])][:4]
def save(name,data):(O/name).write_text(json.dumps(json_ready(data),indent=2),encoding='utf-8')
def child(index):
 from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import _specs,_case_id,_generate_case
 from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
 row=selected[index];spec=next(s for s in _specs() if _case_id(s)==row['case_id']);case=_generate_case(2050,spec)
 target=np.array(case.polynomial.normalized_vector(),dtype=complex);d=case.polynomial.degree;lb,_=catalecticant_diagnostics(target,d)
 t=time.perf_counter();sol=solve_double_vandermonde_auto_mn(case.polynomial,int(row['search_max_m']),int(row['search_max_n']),n_starts=8,seed=case.case_seed,residual_tol=1e-8,optimizer_gtol=1e-12,rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
 nodes=np.array([(sol.b[p],sol.c[q]) for p,q in sol.support]);weights=np.array([sol.Gamma[p,q] for p,q in sol.support]);check=verify(d,target,nodes,weights)
 payload=dict(case_id=row['case_id'],archive_row=row,target=target,degree=d,lower_bound=lb,nodes=nodes,weights=weights,baseline_terms=len(weights),baseline_validation=check,baseline_seconds=time.perf_counter()-t,arms={})
 save(f'case_{index}.json',payload)
 if sol.success and check['success'] and len(weights)>lb:
  for mode in ('hybrid','delete_vp'):
   n,w=nodes.copy(),weights.copy();steps=[];started=time.perf_counter()
   for k in range(len(w)-1,lb-1,-1):
    if mode=='hybrid':step=attempt_reduction(d,target,n,w,k,seed=case.case_seed)
    else:
     step=dict(success=False,target=k,trials=[])
     for removed in np.argsort(abs(w)):
      f=refine(d,target,np.delete(n,removed,axis=0));step['trials'].append(dict(removed=int(removed),fit=f))
      if f['success']:step.update(success=True,nodes=f['nodes'],weights=f['weights']);break
    steps.append(step)
    if not step['success']:break
    n,w=np.array(step['nodes']),np.array(step['weights'])
   payload['arms'][mode]=dict(final_terms=len(w),nodes=n,weights=w,validation=verify(d,target,n,w),seconds=time.perf_counter()-started,steps=steps)
   save(f'case_{index}.json',payload)
 print(json.dumps(dict(index=index,case_id=row['case_id'],baseline=len(weights),arms={m:a['final_terms'] for m,a in payload['arms'].items()})),flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:child(int(sys.argv[1]))
 else:
  save('selection.json',dict(rule='first four archive-order successful cases with recovered_nnz > planted_term_count',selected=selected,baseline='original archive configuration: case metadata grid, 8 starts, gtol=1e-12, seed=case_seed',timeout=120))
  for i in range(4):
   try:
    p=subprocess.run([sys.executable,'-B',__file__,str(i)],capture_output=True,text=True,timeout=120,check=True);print(p.stdout,flush=True)
   except Exception as e:save(f'error_{i}.json',dict(error=str(e),stderr=getattr(e,'stderr','')));print(type(e).__name__,getattr(e,'stderr',''),flush=True)
