"""Run a reproducible exploratory suite; never writes to ternary_waring."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
import scipy
from completion import (HankelLayout, indices, moments, catalecticant_diagnostics,
                        alternating_completion, recover)

ROOT = Path(__file__).resolve().parent


def json_ready(value):
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, complex):
        return {'real': value.real, 'imag': value.imag}
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    return value


def cases():
    return [
        dict(name='linear_two_to_one', degree=1, nodes=[(1,1),(-1,-1)], weights=[.5,.5], expected=1),
        dict(name='quadratic_four_to_three', degree=2,
             nodes=[(-.8,-.4),(.6,-.7),(.3,.9),(-.4,.5)], weights=[1.,.7,1.3,.8], expected=3),
        dict(name='cubic_two', degree=3, nodes=[(-.7,.2),(.6,-.8)], weights=[1.,1.4], expected=2),
        dict(name='cubic_three', degree=3, nodes=[(-.7,.2),(.6,-.8),(.2,.7)], weights=[1.,1.4,.9], expected=3),
        dict(name='quartic_three', degree=4, nodes=[(-.7,.2),(.6,-.8),(.2,.7)], weights=[1.,1.4,.9], expected=3),
        dict(name='quartic_four', degree=4, nodes=[(-.8,-.4),(.6,-.7),(.3,.9),(-.4,.5)], weights=[1.,.7,1.3,.8], expected=4),
        dict(name='shared_b_three', degree=4, nodes=[(.25,-.8),(.25,.1),(.25,.7)], weights=[1.,.7,1.3], expected=3),
        dict(name='signed_three', degree=4, nodes=[(-.7,.2),(.6,-.8),(.2,.7)], weights=[1.,-1.4,.9], expected=3),
        dict(name='complex_weights_two', degree=3, nodes=[(-.7,.2),(.6,-.8)], weights=[1.+.3j,1.4-.2j], expected=2),
        dict(name='close_nodes_three', degree=4, nodes=[(-.7,.2),(-.68,.22),(.2,.7)], weights=[1.,1.4,.9], expected=3),
    ]


def run(args):
    output = ROOT/'results'/args.run_name
    output.mkdir(parents=True, exist_ok=False)
    manifest = cases()
    config = dict(seed=20261013, starts=args.starts, max_iterations=args.iterations,
                  numpy=np.__version__, scipy=scipy.__version__,
                  method='alternating SVD rank projection and observed Hankel projection',
                  node_domain='real', weights='signed or complex; no PSD constraint',
                  acceptance='relative moment and polynomial errors <= 1e-8; completed-moment consistency <= 1e-6',
                  controls='planted completion is recovery-only oracle, never a blind start',
                  baseline='supplied representation; old solver comparison is separate')
    (output/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (output/'manifest.json').write_text(json.dumps(json_ready(manifest), indent=2), encoding='utf-8')
    summaries = []
    for case_index, case in enumerate(manifest):
        d = case['degree']
        target = moments(case['nodes'], case['weights'], d)
        lb, lb_diagnostics = catalecticant_diagnostics(target, d)
        # In this pilot every desired target equals an input-derived lower bound.
        # The planted representation is used only to synthesize and label data.
        k = lb
        if k != case['expected']:
            raise RuntimeError('Pilot target no longer matches input-derived lower bound')
        # An interior basis large enough for k atoms, plus one border.
        t = max((d+2)//2, 1)
        while len(indices(t-1)) < k:
            t += 1
        if case['name']=='shared_b_three':
            t = max(t, 3)  # univariate degree-two basis required to distinguish 3 nodes
        layout = HankelLayout(d, t)
        planted_h = moments(case['nodes'], case['weights'], 2*t)
        oracle = recover(layout, planted_h, len(case['weights']), target) if len(case['weights'])<=layout.interior_count else {'success':False,'reason':'interior_too_small_for_supplied_terms'}
        attempts = []
        started = time.perf_counter()
        rng = np.random.default_rng(config['seed']+case_index)
        for start in range(args.starts):
            h = np.zeros(len(layout.extended), dtype=complex)
            if start:
                scale = max(1e-2, float(np.linalg.norm(target)/np.sqrt(len(target))))
                h = rng.normal(0, .25*scale, len(h)).astype(complex)
                if np.max(np.abs(target.imag))>0:
                    h += 1j*rng.normal(0, .25*scale, len(h))
            initial = h.copy()
            initial[:layout.known_count] = target
            result = alternating_completion(layout, target, k, h, max_iterations=args.iterations)
            result['start'] = start
            result['initial_moments'] = initial
            attempts.append(result)
        successful = [a for a in attempts if a['success']]
        best = min(successful, key=lambda a:a['recovery']['polynomial_relative_error']) if successful else min(attempts, key=lambda a:a['relative_rank_tail'])
        # Negative rank target: known-data lower bounds are evidence, not optimizer failures.
        negative = None
        if k>1:
            negative = alternating_completion(layout, target, k-1,
                np.zeros(len(layout.extended), dtype=complex), max_iterations=min(args.iterations,1000))
        summary = dict(case=case['name'], degree=d, supplied_terms=len(case['weights']),
            target_terms=k, catalecticant_lower_bound=lb, hankel_order=t,
            unknown_moments=len(layout.extended)-layout.known_count,
            success=bool(successful), successes=len(successful), starts=args.starts,
            reduced_from_supplied=bool(successful and k<len(case['weights'])),
            best_rank_tail=best['relative_rank_tail'],
            best_polynomial_error=(best['recovery'] or {}).get('polynomial_relative_error'),
            best_moment_error=(best['recovery'] or {}).get('moment_relative_error'),
            best_reason=(best['recovery'] or {}).get('reason'),
            oracle_recovery_success=oracle['success'],
            below_target_success=negative['success'] if negative else None,
            below_target_excluded_by_lb=(k-1<lb) if negative else None,
            seconds=time.perf_counter()-started)
        payload=dict(case=case, summary=summary, lower_bound_diagnostics=lb_diagnostics,
            oracle_recovery=oracle, attempts=attempts, below_target_control=negative)
        (output/(case['name']+'.json')).write_text(json.dumps(json_ready(payload), indent=2),encoding='utf-8')
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    with (output/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader();writer.writerows(summaries)
    (output/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='pilot_v1')
    parser.add_argument('--starts',type=int,default=6)
    parser.add_argument('--iterations',type=int,default=3000)
    run(parser.parse_args())
