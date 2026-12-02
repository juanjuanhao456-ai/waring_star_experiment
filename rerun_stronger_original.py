"""Increase original solver restarts on the fixed formal residual case."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from completion import catalecticant_diagnostics
from hybrid import verify
from run_experiment import json_ready
from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import _specs,_case_id,_generate_case
from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'/'directed_gap_v1'
case_id='dv5000_v1_G1_d05_r04_closer_linear_forms_broad_affine_balanced_i0023'
starts=int(sys.argv[1]);grid=int(sys.argv[2])
spec=next(s for s in _specs() if _case_id(s)==case_id)
case=_generate_case(2050,spec)
target=np.asarray(case.polynomial.normalized_vector(),dtype=complex)
lb,_=catalecticant_diagnostics(target,case.polynomial.degree)
started=time.perf_counter()
sol=solve_double_vandermonde_auto_mn(case.polynomial,grid,grid,n_starts=starts,
    seed=case.case_seed,residual_tol=1e-8,optimizer_gtol=1e-12,
    rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
nodes=np.asarray([(sol.b[p],sol.c[q]) for p,q in sol.support])
weights=np.asarray([sol.Gamma[p,q] for p,q in sol.support])
check=verify(case.polynomial.degree,target,nodes,weights)
record=dict(case_id=case_id,max_grid=grid,requested_starts=starts,
    executed_starts_total=sum(int(x.get('executed_n_starts') or 0) for x in sol.grid_history if x['evaluated']),
    elapsed_seconds=time.perf_counter()-started,selected_grid=[sol.selected_m,sol.selected_n],
    terms=len(weights),success=bool(sol.success and check['success']),validation=check,
    target=target,nodes=nodes,weights=weights,grid_history=sol.grid_history)
(OUT/f'original_grid{grid}_starts{starts}.json').write_text(json.dumps(json_ready(record),indent=2),encoding='utf-8')
print(json.dumps(dict(grid=grid,starts=starts,executed=record['executed_starts_total'],
                      selected=record['selected_grid'],terms=len(weights),success=record['success'],
                      seconds=round(record['elapsed_seconds'],2))),flush=True)
