"""Reproduce all remaining certified-rank-gap G1 archive cases read-only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import csv,json,sys,time
from pathlib import Path
import numpy as np
from completion import catalecticant_diagnostics
from hybrid import verify
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'
OUT.mkdir(parents=True,exist_ok=True)
ARCHIVE=ROOT/'data'/'reference'/'general-waring-results.csv'
with ARCHIVE.open(encoding='utf-8-sig') as stream:
    rows=list(csv.DictReader(stream))
selected=[row for row in rows if row['success'].lower()=='true'
          and row['planted_term_count'] and row['rank_lower_bound']
          and int(row['rank_lower_bound'])==int(row['planted_term_count'])
          and int(row['recovered_nnz'])>int(row['planted_term_count'])]
selected=selected[4:]
def save(name,data):
    (OUT/name).write_text(json.dumps(json_ready(data),indent=2),encoding='utf-8')

def run(index):
    from ternary_waring.double_vandermonde_sparse.general_waring_large_v1_cases import _specs,_case_id,_generate_case
    from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
    row=selected[index]
    spec=next(s for s in _specs() if _case_id(s)==row['case_id'])
    case=_generate_case(2050,spec)
    target=np.array(case.polynomial.normalized_vector(),dtype=complex)
    d=case.polynomial.degree
    lb,diag=catalecticant_diagnostics(target,d)
    if lb!=int(row['planted_term_count']):
        raise AssertionError('rank certificate changed')
    started=time.perf_counter()
    sol=solve_double_vandermonde_auto_mn(case.polynomial,int(row['search_max_m']),int(row['search_max_n']),
            n_starts=8,seed=case.case_seed,residual_tol=1e-8,optimizer_gtol=1e-12,
            rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
    nodes=np.array([(sol.b[p],sol.c[q]) for p,q in sol.support])
    weights=np.array([sol.Gamma[p,q] for p,q in sol.support])
    valid=verify(d,target,nodes,weights)
    result=dict(case_id=row['case_id'],archive_row=row,degree=d,lower_bound=lb,
                baseline_terms=len(weights),baseline_valid=valid,
                nodes=nodes,weights=weights,target=target,
                baseline_seconds=time.perf_counter()-started,
                selected_grid=[sol.selected_m,sol.selected_n],
                success=bool(sol.success and valid['success']))
    save(f'case_{index}.json',result)
    print(json.dumps(dict(index=index,case_id=row['case_id'],
                          archived=row['recovered_nnz'],current=len(weights),
                          valid=result['success'],seconds=round(result['baseline_seconds'],1))),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        save('selection.json',dict(rule='remaining archive-order G1 successes with recovered_nnz>planted=rank_lower_bound',
                                   rows=selected,solver='archive per-case grid, 8 starts, gtol1e-12, case_seed'))
        print(json.dumps([r['case_id'] for r in selected]))
