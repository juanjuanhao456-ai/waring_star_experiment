"""Deterministic rank-five quartic screen, including observed-only baseline."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import numpy as np
from completion import HankelLayout, catalecticant_diagnostics, moments, recover
from hybrid import refine
from run_experiment import json_ready

OUT = Path(__file__).resolve().parent / 'results' / 'exclusive_star_v1'
layout = HankelLayout(4, 3)
rows = []
for i in range(18):
    rng = np.random.default_rng(20261050+i)
    nodes = rng.uniform(-.85, .85, (5, 2))
    if i%3:
        direction = rng.normal(size=2)
        direction /= np.linalg.norm(direction)
        nodes[1] = nodes[0] + (.02 if i%3==1 else .08)*direction
    weights = rng.uniform(.5, 1.5, 5)
    if i%2:
        weights[1] *= -1
    target = moments(nodes, weights, 4)
    lb, diagnostics = catalecticant_diagnostics(target, 4)
    h = np.zeros(len(layout.extended), dtype=complex)
    h[:layout.known_count] = target
    try:
        rec = recover(layout, h, 5, target)
        fit = refine(4, target, rec['nodes']) if 'nodes' in rec else dict(success=False)
        success = bool(fit['success'])
        reason = rec['reason']
    except Exception as error:
        success = False
        reason = type(error).__name__ + ': ' + str(error)
    rows.append(dict(index=i, degree=4, planted_terms=5, lower_bound=lb,
                     target=target, construction_nodes=nodes,
                     construction_weights=weights, case_seed=89000+i,
                     known_only_success=success, known_only_reason=reason,
                     fifth_singular=diagnostics[2]['singular_values'][4]))
(OUT/'quartic_rank5_manifest.json').write_text(json.dumps(json_ready(rows), indent=2), encoding='utf-8')
print(json.dumps(dict(total=len(rows), lb5=sum(x['lower_bound']==5 for x in rows),
                      known_fail=[x['index'] for x in rows if x['lower_bound']==5 and not x['known_only_success']])))
