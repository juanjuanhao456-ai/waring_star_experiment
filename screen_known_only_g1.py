"""Pre-screen every G1 degree-five four-term case using observed moments only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,time
from pathlib import Path
import numpy as np
from completion import HankelLayout,catalecticant_diagnostics,recover
from hybrid import refine
from run_experiment import json_ready
from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import _specs,_case_id,_generate_case

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'exclusive_star_v1'
OUT.mkdir(parents=True,exist_ok=True)
rows=[]
for spec in _specs():
 if spec.degree!=5 or spec.planted_term_count!=4:continue
 case=_generate_case(2050,spec)
 target=np.asarray(case.polynomial.normalized_vector(),dtype=complex)
 lb,rankdiag=catalecticant_diagnostics(target,5)
 layout=HankelLayout(5,3)
 h=np.zeros(len(layout.extended),dtype=complex);h[:layout.known_count]=target
 started=time.perf_counter()
 try:
  rec=recover(layout,h,4,target)
  fit=refine(5,target,rec['nodes']) if 'nodes' in rec else dict(success=False,reason='no_nodes')
  row=dict(case_id=case.case_id,case_seed=case.case_seed,degree=5,planted=4,lb=lb,
           difficulty=spec.difficulty_class,replicate=spec.replicate,
           known_only_success=bool(fit['success']),known_only_error=fit.get('polynomial_relative'),
           recovery_reason=rec['reason'],seconds=time.perf_counter()-started,
           archive_grid=[case.search_max_m,case.search_max_n])
 except Exception as error:
  row=dict(case_id=case.case_id,case_seed=case.case_seed,degree=5,planted=4,lb=lb,
           difficulty=spec.difficulty_class,replicate=spec.replicate,
           known_only_success=False,error=type(error).__name__+': '+str(error))
 rows.append(row)
(OUT/'known_only_g1_d5r4.json').write_text(json.dumps(json_ready(rows),indent=2),encoding='utf-8')
print(json.dumps(dict(total=len(rows),lb4=sum(x['lb']==4 for x in rows),
                      failed=sum(not x['known_only_success'] for x in rows),
                      failed_lb4=[x['case_id'] for x in rows if x['lb']==4 and not x['known_only_success']][:30])),flush=True)
