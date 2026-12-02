"""Predeclared close-node quartics for an exclusive star-search test."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from completion import moments,catalecticant_diagnostics
from hybrid import verify
from run_experiment import json_ready
from ternary_waring.polynomial import TernaryHomogeneousPolynomial
from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'exclusive_star_v1';OUT.mkdir(parents=True,exist_ok=True)
def save(name,data):(OUT/name).write_text(json.dumps(json_ready(data),indent=2),encoding='utf-8')
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v

def generate():
 rows=[]
 for i in range(12):
  rng=np.random.default_rng(20261020+i)
  nodes=rng.uniform(-.8,.8,(4,2))
  delta=(.01,.02,.04,.08)[i%4]
  direction=rng.normal(size=2);direction/=np.linalg.norm(direction)
  nodes[1]=nodes[0]+delta*direction
  weights=rng.uniform(.6,1.4,4)
  if i%2:weights[1]*=-.8
  if i%4==3:weights[2]*=-1
  target=moments(nodes,weights,4)
  lb,diag=catalecticant_diagnostics(target,4)
  rows.append(dict(index=i,degree=4,planted_terms=4,delta=delta,
                   case_seed=87000+i,target=target,
                   # Construction data are saved for independent oracle checks,
                   # and never passed to solver or postprocessors.
                   construction_nodes=nodes,construction_weights=weights,
                   lower_bound=lb,rank_diagnostics=diag))
 save('quartic_manifest.json',rows)
 print(json.dumps(dict(total=len(rows),lb4=sum(x['lower_bound']==4 for x in rows),
                       lb=[x['lower_bound'] for x in rows])))

def run(i,starts,manifest='quartic_manifest.json'):
 rows=decode(json.loads((OUT/manifest).read_text()))
 case=rows[i];target=np.asarray(case['target'])
 d=case['degree']
 poly=TernaryHomogeneousPolynomial.from_normalized_vector(d,target.real)
 started=time.perf_counter()
 sol=solve_double_vandermonde_auto_mn(poly,4,4,n_starts=starts,seed=case['case_seed'],
       residual_tol=1e-8,optimizer_gtol=1e-12,rank_lower_bound=case['lower_bound'],
       catalecticant_guided_pruning=True,adaptive_multistart=True)
 nodes=np.asarray([(sol.b[p],sol.c[q]) for p,q in sol.support])
 weights=np.asarray([sol.Gamma[p,q] for p,q in sol.support])
 check=verify(d,target,nodes,weights)
 result=dict(index=i,degree=d,lower_bound=case['lower_bound'],
             starts=starts,grid=[4,4],selected_grid=[sol.selected_m,sol.selected_n],
             executed_starts_total=sum(int(x.get('executed_n_starts') or 0) for x in sol.grid_history if x['evaluated']),
             success=bool(sol.success and check['success']),terms=len(weights),
             elapsed_seconds=time.perf_counter()-started,
             validation=check,target=target,nodes=nodes,weights=weights,
             grid_history=sol.grid_history)
 label='quintic_rank5' if manifest=='quintic_rank5_manifest.json' else ('quartic_rank5' if manifest=='quartic_rank5_manifest.json' else 'quartic')
 save(f'{label}_original_{i:02d}_starts{starts}.json',result)
 print(json.dumps(dict(index=i,starts=starts,terms=len(weights),success=result['success'],
                       lb=case['lower_bound'],seconds=round(result['elapsed_seconds'],1))),flush=True)

if __name__=='__main__':
 if len(sys.argv)==1:generate()
 else:run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'quartic_manifest.json')
