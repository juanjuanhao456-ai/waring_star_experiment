"""Independent high-precision coefficient verification for directed-star trial."""
import json
from pathlib import Path
import mpmath as mp
import numpy as np
from completion import indices,catalecticant_diagnostics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'
mp.mp.dps=70
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def num(x):
 if isinstance(x,dict) and set(x)=={'real','imag'}:
  return mp.mpc(str(x['real']),str(x['imag']))
 return mp.mpc(str(x))
def verify(d,target,nodes,weights):
 tar=[num(x) for x in target];pairs=[[num(v) for v in a] for a in nodes];w=[num(v) for v in weights]
 rebuilt=[];multipliers=[]
 for j,k in indices(d):
  rebuilt.append(sum(ww*(pair[0]**j)*(pair[1]**k) for pair,ww in zip(pairs,w)))
  multipliers.append(mp.factorial(d)/(mp.factorial(d-j-k)*mp.factorial(j)*mp.factorial(k)))
 absolute=mp.sqrt(sum(abs(a-b)**2 for a,b in zip(rebuilt,tar)))
 relative=mp.sqrt(sum(abs(c*(a-b))**2 for a,b,c in zip(rebuilt,tar,multipliers)))/mp.sqrt(sum(abs(c*b)**2 for b,c in zip(tar,multipliers)))
 return float(absolute),float(relative)
def plain(x):
 if isinstance(x,dict) and set(x)=={'real','imag'}:return complex(x['real'],x['imag'])
 return complex(x)

rows=[];verified=0
for index in (1,3):
 case=read(f'case_{index}.json');multi=read(f'multistart_{index}.json')
 checks=[]
 for label,item in [('baseline',case)]+[(f'{i}_{stage}',trial[stage]) for i,trial in enumerate(multi['trials']) for stage in ('before','after') if trial[stage]['success']]:
  err=verify(case['degree'],case['target'],item['nodes'],item['weights'])
  if err[0]>1e-8 or err[1]>1e-8:raise AssertionError((index,label,err))
  verified+=1;checks.append(dict(label=label,moment_absolute=err[0],polynomial_relative=err[1]))
 target=np.asarray([plain(x) for x in case['target']]);lb,diag=catalecticant_diagnostics(target,case['degree'])
 rows.append(dict(index=index,case_id=case['case_id'],R=case['baseline_terms'],r=case['lower_bound'],
     computed_lower_bound=lb,rank_diagnostics=diag,
     random_success=sum(x['before']['success'] for x in multi['trials']),
     directed_success=sum(x['after']['success'] for x in multi['trials']),
     directed_only=sum(x['after']['success'] and not x['before']['success'] for x in multi['trials']),
     baseline_error=checks[0],max_checked_polynomial_error=max(x['polynomial_relative'] for x in checks),
     verified_count=len(checks),sum_optimizer_nfev=sum(x['optimizer_nfev'] for x in multi['trials']),
     total_multistart_seconds=sum(x['seconds'] for x in multi['trials'])))
node=read('node_multistart_3.json');case=read('case_3.json')
node_checks=[]
for item in node['trials']:
 if not item['success']:continue
 err=verify(case['degree'],case['target'],item['nodes'],item['weights'])
 if err[0]>1e-8 or err[1]>1e-8:raise AssertionError((item['label'],err))
 node_checks.append(dict(label=item['label'],moment_absolute=err[0],polynomial_relative=err[1]))
verified+=len(node_checks)
known_only=read('node_controls_1.json')
formal_case=read('case_1.json')
formal_controls=[]
for item in known_only['trials']:
 if not item['success']:continue
 err=verify(formal_case['degree'],formal_case['target'],item['nodes'],item['weights'])
 if err[0]>1e-8 or err[1]>1e-8:raise AssertionError((item['label'],err))
 formal_controls.append(dict(label=item['label'],moment_absolute=err[0],polynomial_relative=err[1]))
verified+=len(formal_controls)
stronger_original=read('original_grid4_starts16.json')
stronger_error=verify(formal_case['degree'],formal_case['target'],
                      stronger_original['nodes'],stronger_original['weights'])
if stronger_error[0]>1e-8 or stronger_error[1]>1e-8:
    raise AssertionError(('original_grid4_starts16',stronger_error))
verified+=1
analysis=dict(formal_and_restricted=rows,node_controls=dict(
    top_four_success=node['trials'][0]['success'],
    old_subset_success=sum(x['success'] for x in node['trials'][1:13]),
    uniform_success=sum(x['success'] for x in node['trials'][13:]),
    verified_successes=node_checks,total_seconds=sum(x['seconds'] for x in node['trials'])),
    formal_node_controls=formal_controls,
    stronger_original=dict(grid=stronger_original['max_grid'],
                           starts=stronger_original['requested_starts'],
                           executed=stronger_original['executed_starts_total'],
                           terms=stronger_original['terms'],
                           seconds=stronger_original['elapsed_seconds'],
                           moment_absolute=stronger_error[0],
                           polynomial_relative=stronger_error[1]),
    total_independently_verified=verified)
(OUT/'analysis.json').write_text(json.dumps(analysis,indent=2),encoding='utf-8')
print(json.dumps(dict(rows=[{k:x[k] for k in ('index','R','r','random_success','directed_success','directed_only','max_checked_polynomial_error','total_multistart_seconds')} for x in rows],
                      node_top=node['trials'][0]['success'],node_random_old=analysis['node_controls']['old_subset_success'],
                      node_uniform=analysis['node_controls']['uniform_success'],verified=verified),indent=2))
