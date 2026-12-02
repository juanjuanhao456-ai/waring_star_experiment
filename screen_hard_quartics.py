"""Deterministic 48-case near-collision screen before expensive original runs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from completion import moments,catalecticant_diagnostics
from hybrid import refine
from known_only_apolar_quartic import extract
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'/'exclusive_star_v1'
rows=[]
for i in range(48):
 rng=np.random.default_rng(20261030+i)
 nodes=rng.uniform(-.8,.8,(4,2))
 delta=(1e-4,2e-4,5e-4,1e-3,2e-3,5e-3)[i%6]
 direction=rng.normal(size=2);direction/=np.linalg.norm(direction)
 nodes[1]=nodes[0]+delta*direction
 weights=rng.uniform(.6,1.4,4)
 if i%2:weights[1]*=-.8
 if i%5==4:weights[2]*=-1
 target=moments(nodes,weights,4)
 lb,diag=catalecticant_diagnostics(target,4)
 try:
  candidate,singular,roots=extract(target.real)
  fit=refine(4,target,candidate) if len(candidate)==4 else dict(success=False,reason=f'{len(candidate)}_real_nodes')
  known_success=bool(fit['success']);known_error=fit.get('polynomial_relative')
 except Exception as error:
  known_success=False;known_error=type(error).__name__+': '+str(error)
 rows.append(dict(index=i,degree=4,delta=delta,case_seed=88000+i,lower_bound=lb,
                  target=target,construction_nodes=nodes,construction_weights=weights,
                  known_only_success=known_success,known_only_error=known_error,
                  fourth_singular=diag[2]['singular_values'][3],
                  fifth_singular=diag[2]['singular_values'][4]))
(OUT/'quartic_hard_manifest.json').write_text(json.dumps(json_ready(rows),indent=2),encoding='utf-8')
print(json.dumps(dict(total=len(rows),lb4=sum(x['lower_bound']==4 for x in rows),
                      known_fail=[(x['index'],x['delta'],x['fourth_singular']) for x in rows if x['lower_bound']==4 and not x['known_only_success']])),flush=True)
