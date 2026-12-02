"""Stage A: rescue stored proposals. Stage B: screened original-solver reductions."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from completion import moments,catalecticant_diagnostics
from hybrid import refine,verify,attempt_reduction
from run_experiment import json_ready,cases

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'hybrid_v1'


def decode(value):
    if isinstance(value,dict):
        if set(value)=={'real','imag'}:return complex(value['real'],value['imag'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


def save(name,value):
    (OUT/name).write_text(json.dumps(json_ready(value),indent=2),encoding='utf-8')


def rescue():
    """Reuse all 60 saved candidates; no change to original blind completions."""
    rows=[]
    for case in cases():
        payload=decode(json.loads((ROOT/'results'/'pilot_v1'/(case['name']+'.json')).read_text()))
        target=moments(case['nodes'],case['weights'],case['degree'])
        attempts=[]
        for a in payload['attempts']:
            recovery=a['recovery'] or {}
            if 'nodes' not in recovery:
                attempts.append(dict(start=a['start'],available=False,reason=recovery.get('reason')))
                continue
            nodes=np.asarray(recovery['nodes']);weights=np.asarray(recovery['weights'])
            before=verify(case['degree'],target,nodes,weights)
            after=refine(case['degree'],target,nodes)
            attempts.append(dict(start=a['start'],available=True,before=before,after=after))
        row=dict(case=case['name'],available=sum(a['available'] for a in attempts),
            before_success=sum(a.get('before',{}).get('success',False) for a in attempts),
            after_success=sum(a.get('after',{}).get('success',False) for a in attempts),
            rescued=sum(a['available'] and not a['before']['success'] and a['after']['success'] for a in attempts),
            target=payload['summary']['target_terms'])
        rows.append(row);save('rescue_'+case['name']+'.json',dict(case=case,summary=row,attempts=attempts))
        print(json.dumps(row),flush=True)
    save('rescue_summary.json',rows)


def screen(limit):
    from ternary_waring.polynomial import TernaryHomogeneousPolynomial
    from ternary_waring.double_vandermonde_sparse.mn_search import solve_double_vandermonde_auto_mn
    rows=[];reductions=[]
    # Predeclared finite exploration, every result (including failures) saved.
    configs=[(3,3),(3,4),(4,3),(4,4)]
    for i in range(limit):
        degree,planted=configs[i%len(configs)]
        rng=np.random.default_rng(314159+i)
        nodes=rng.uniform(-.9,.9,(planted,2))
        weights=rng.uniform(.4,1.5,planted)
        if i%3==2:weights[0]*=-1
        target=moments(nodes,weights,degree)
        lb,diagnostics=catalecticant_diagnostics(target,degree)
        poly=TernaryHomogeneousPolynomial.from_normalized_vector(degree,target.real)
        started=time.perf_counter()
        try:
            result=solve_double_vandermonde_auto_mn(poly,3,3,n_starts=1,seed=271828+i,
                residual_tol=1e-8,optimizer_gtol=1e-8,
                rank_lower_bound=lb,catalecticant_guided_pruning=True,adaptive_multistart=True)
            old_nodes=np.array([(result.b[p],result.c[q]) for p,q in result.support])
            old_weights=np.array([result.Gamma[p,q] for p,q in result.support])
            check=verify(degree,target,old_nodes,old_weights)
            valid=bool(result.success and check['success'])
            row=dict(index=i,degree=degree,planted_terms=planted,lower_bound=lb,
                original_success=valid,original_terms=result.nnz,original_validation=check,
                baseline_seconds=time.perf_counter()-started,
                eligible=bool(valid and result.nnz>lb))
            case=dict(index=i,degree=degree,input_nodes=nodes,input_weights=weights,target=target,
                original_nodes=old_nodes,original_weights=old_weights,
                original_grid=[result.selected_m,result.selected_n],summary=row,
                lower_bound_diagnostics=diagnostics)
            save(f'screen_{i:03d}.json',case)
            if row['eligible']:
                current_nodes,current_weights=old_nodes,old_weights
                steps=[]
                for k in range(len(old_weights)-1,lb-1,-1):
                    step=attempt_reduction(degree,target,current_nodes,current_weights,k,seed=161803+i)
                    steps.append(step)
                    if not step['success']:break
                    current_nodes,current_weights=step['nodes'],step['weights']
                reduced=len(current_weights)<len(old_weights)
                hybrid=dict(index=i,degree=degree,original_terms=len(old_weights),
                    final_terms=len(current_weights),lower_bound=lb,reduced=reduced,
                    final_validation=verify(degree,target,current_nodes,current_weights),
                    nodes=current_nodes,weights=current_weights,steps=steps)
                save(f'hybrid_{i:03d}.json',hybrid);reductions.append(hybrid)
                row.update(hybrid_reduced=reduced,hybrid_terms=len(current_weights))
        except Exception as error:
            row=dict(index=i,degree=degree,planted_terms=planted,lower_bound=lb,
                     original_success=False,error=type(error).__name__+': '+str(error))
        rows.append(row);save('screen_summary.json',rows)
        print(json.dumps(json_ready(row)),flush=True)
    save('reduction_summary.json',[{k:r[k] for k in ('index','degree','original_terms','final_terms','lower_bound','reduced','final_validation')} for r in reductions])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['rescue','screen'],required=True)
    parser.add_argument('--limit',type=int,default=24);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='rescue':rescue()
    else:screen(args.limit)
