"""Bounded comparison with the original solver, read-only imports.

Both methods receive coefficients only. Target rank in AP is derived from
the numerical Catalecticant lower bound for these selected examples.
This tiny suite is not a general performance benchmark.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from run_experiment import cases, json_ready
from completion import moments, indices, catalecticant_diagnostics

ROOT=Path(__file__).resolve().parent


def child(name):
    from ternary_waring.polynomial import TernaryHomogeneousPolynomial
    from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
    case=next(c for c in cases() if c['name']==name)
    target=moments(case['nodes'],case['weights'],case['degree'])
    if np.max(np.abs(target.imag))==0:
        target=target.real
    poly=TernaryHomogeneousPolynomial.from_normalized_vector(case['degree'],target)
    lb,_=catalecticant_diagnostics(target,case['degree'])
    # Explicit resource bound. No planted nodes or support enter the solver.
    bound=min(4,max(1,lb))
    started=time.perf_counter()
    result=solve_double_vandermonde_auto_mn(poly,bound,bound,n_starts=2,
        seed=20261013,residual_tol=1e-8,optimizer_gtol=1e-8,
        rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
    row=dict(case=name,success=result.success,nnz=result.nnz,
        polynomial_error=result.polynomial_residual,moment_absolute_error=result.residual_norm,
        grid=[result.selected_m,result.selected_n],seconds=time.perf_counter()-started,
        max_m=bound,max_n=bound,n_starts=2,optimizer_gtol=1e-8,
        nodes=[[float(result.b[p]),float(result.c[q])] for p,q in result.support],
        weights=[result.Gamma[p,q] for p,q in result.support])
    print(json.dumps(json_ready(row)),flush=True)


def main():
    names=['quadratic_four_to_three','cubic_three','quartic_four','close_nodes_three']
    rows=[]
    for name in names:
        started=time.perf_counter()
        try:
            p=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--case',name],
                capture_output=True,text=True,timeout=30,check=True)
            row=json.loads(p.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            row=dict(case=name,success=None,status='budget_timeout',seconds=time.perf_counter()-started)
        except subprocess.CalledProcessError as error:
            row=dict(case=name,success=False,status='error',error=error.stderr)
        rows.append(row)
        print(json.dumps(row),flush=True)
        (ROOT/'results'/'original_comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case');args=p.parse_args()
    if args.case:child(args.case)
    else:main()
