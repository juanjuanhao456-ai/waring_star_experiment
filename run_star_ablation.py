"""Controlled ablation: alter only unknown moments before identical recovery/VP.

Inputs are saved solver outputs. Planted nodes are never passed to an arm.
Each arm has the same target term count, recovery routine, and VP budget.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import sys
import time
import numpy as np
from completion import HankelLayout, indices, moments, recover
from hybrid import refine, verify
from run_experiment import json_ready

ROOT = Path(__file__).resolve().parent
TARGET_MODE = 'lower_bound' if '--lower-bound' in sys.argv else 'one_less'
OUT = ROOT/'results'/('star_ablation_lb_v1' if TARGET_MODE == 'lower_bound' else 'star_ablation_v1')
OUT.mkdir(parents=True, exist_ok=True)
CASES = ([('archive', i) for i in (0, 3)] +
         [('restricted', i) for i in (4, 8, 15, 19)] +
         [('strong', i) for i in (1, 5, 9, 13, 17, 21)])
STEPS = (0, 50, 200, 1000)
RANDOM_REPEATS = 3
SEED = 20261015


def decode(value):
    if isinstance(value, dict):
        if set(value) == {'real', 'imag'}:
            return complex(value['real'], value['imag'])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def load_case(group, index):
    if group == 'archive':
        path = ROOT/'results'/'archive_residual_v1'/f'case_{index}.json'
        data = decode(json.loads(path.read_text(encoding='utf-8')))
        return data['degree'], np.asarray(data['target']), np.asarray(data['nodes']), np.asarray(data['weights']), data['lower_bound']
    if group == 'restricted':
        path = ROOT/'results'/'hybrid_v1'/f'screen_{index:03d}.json'
        data = decode(json.loads(path.read_text(encoding='utf-8')))
        return data['degree'], np.asarray(data['target']), np.asarray(data['original_nodes']), np.asarray(data['original_weights']), data['summary']['lower_bound']
    path = ROOT/'results'/'hybrid_v2'/f'baseline_{index:03d}.json'
    data = decode(json.loads(path.read_text(encoding='utf-8')))
    return data['summary']['degree'], np.asarray(data['target']), np.asarray(data['nodes']), np.asarray(data['weights']), data['summary']['lower_bound']


def evaluate(layout, h, target, k, label, step, distance):
    started = time.perf_counter()
    try:
        rec = recover(layout, h, k, target)
        result = dict(label=label, step=step, star_distance=float(distance),
                      extraction_reason=rec['reason'],
                      extraction_success=bool(rec['success']),
                      extraction_error=rec.get('polynomial_relative_error'),
                      node_imag_max=rec.get('node_imag_max'),
                      rank_tail=rec.get('extended_singular_values', [None])[k:])
        if 'nodes' in rec:
            fit = refine(layout.degree, target, rec['nodes'], max_nfev=1000)
            result.update(success=bool(fit['success']),
                          polynomial_relative=fit.get('polynomial_relative'),
                          moment_absolute=fit.get('moment_absolute'),
                          nodes=fit.get('nodes'), weights=fit.get('weights'),
                          nfev=fit.get('nfev'))
        else:
            result['success'] = False
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        result = dict(label=label, step=step, star_distance=float(distance),
                      success=False, error=type(error).__name__+': '+str(error))
    result['seconds'] = time.perf_counter()-started
    return result


def run_case(group, index):
    d, target, nodes, weights, lb = load_case(group, index)
    before = verify(d, target, nodes, weights)
    if not before['success'] or len(weights) <= lb:
        raise ValueError(f'Ineligible saved solver result: {group} {index}')
    k = lb if TARGET_MODE == 'lower_bound' else len(weights)-1
    t = max((d+2)//2, 2)
    while len(indices(t-1)) < k:
        t += 1
    layout = HankelLayout(d, t)
    initial = moments(nodes, weights, 2*t)
    initial[:layout.known_count] = target
    h = initial.copy()
    rng = np.random.default_rng(SEED + 1000*CASES.index((group,index)))
    evaluations = []
    snapshots = {}
    started = time.perf_counter()
    for step in range(max(STEPS)+1):
        if step in STEPS:
            snapshots[step] = h.copy()
            distance = np.linalg.norm(h[layout.known_count:]-initial[layout.known_count:])
            evaluations.append(evaluate(layout, h, target, k, 'projection', step, distance))
        if step < max(STEPS):
            H = layout.matrix(h)
            u, s, vh = np.linalg.svd(H, full_matrices=False)
            h = layout.project_hankel((u[:,:k]*s[:k])@vh[:k,:], target)
            if not np.all(np.isfinite(h)):
                raise FloatingPointError('Nonfinite projected moments')
    for step in STEPS[1:]:
        distance = np.linalg.norm(snapshots[step][layout.known_count:]-initial[layout.known_count:])
        for repeat in range(RANDOM_REPEATS):
            delta = rng.normal(size=len(initial)-layout.known_count)
            delta = distance*delta/np.linalg.norm(delta)
            random_h = initial.copy()
            random_h[layout.known_count:] += delta
            evaluations.append(evaluate(layout, random_h, target, k,
                                        f'random_{repeat}', step, distance))
    row = dict(group=group,index=index,degree=d,original_terms=len(weights),
               target_terms=k,lower_bound=lb,baseline_check=before,
               order=t,known_count=layout.known_count,
               unknown_count=len(initial)-layout.known_count,
               target=target,baseline_nodes=nodes,baseline_weights=weights,
               initial_moments=initial,snapshots=snapshots,
               evaluations=evaluations,seconds=time.perf_counter()-started)
    path = OUT/f'{group}_{index:03d}.json'
    path.write_text(json.dumps(json_ready(row),indent=2),encoding='utf-8')
    flags = [(x['label'],x['step']) for x in evaluations if x['success']]
    print(json.dumps(dict(group=group,index=index,R=len(weights),k=k,
                          success=flags,seconds=round(row['seconds'],2))),flush=True)
    return row


if __name__ == '__main__':
    config = dict(cases=CASES,steps=STEPS,random_repeats=RANDOM_REPEATS,seed=SEED,
                  k=TARGET_MODE,
                  controls='same input solution, same observed coefficients, same recovery and VP budget',
                  interpretation='projection changes unknown moments only; random perturbations matched in Euclidean distance',
                  acceptance='original verify: absolute moments and relative ordinary coefficients <=1e-8')
    (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    summaries=[]
    for group,index in CASES:
        try:
            result=run_case(group,index)
            summaries.append(dict(group=group,index=index,R=result['original_terms'],k=result['target_terms'],
                                  success=[(x['label'],x['step']) for x in result['evaluations'] if x['success']]))
        except Exception as error:
            summaries.append(dict(group=group,index=index,error=type(error).__name__+': '+str(error)))
            print(json.dumps(summaries[-1]),flush=True)
        (OUT/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
