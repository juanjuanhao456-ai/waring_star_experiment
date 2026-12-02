"""Aggregate the predeclared exclusivity controls without hand counting."""
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent/'results'/'exclusive_star_v1'
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))

g1=read('known_only_g1_d5r4.json')
q4=read('known_only_apolar_quartics.json')
q4h=read('quartic_hard_manifest.json')
q5=read('quartic_rank5_manifest.json')
q5screen=read('quartic_rank5_node_prescreen.json')
p5=read('quintic_rank5_manifest.json')
p5relaxed=read('known_only_quintic_relaxed.json')
full=[]
for i in range(3):
    original=read(f'quartic_rank5_original_{i:02d}_starts16.json')
    star=read(f'rank5_directed_{i:02d}.json')['trials']
    node=read(f'rank5_node_controls_{i:02d}.json')['trials']
    full.append(dict(index=i,original_terms=original['terms'],lower_bound=original['lower_bound'],
                     original_valid=original['success'],
                     random_star=sum(x['before']['success'] for x in star),
                     directed_star=sum(x['after']['success'] for x in star),
                     direct_node=sum(x['success'] for x in node),
                     strict_random_star=sum(x['before']['success'] and x['before']['polynomial_relative']<=1e-10 for x in star),
                     strict_directed_star=sum(x['after']['success'] and x['after']['polynomial_relative']<=1e-10 for x in star),
                     strict_direct_node=sum(x['success'] and x['error']<=1e-10 for x in node)))
summary=dict(g1_d5r4=dict(total=len(g1),known_success=sum(x['known_only_success'] for x in g1)),
             quartic_r4=dict(moderate_total=len(q4),moderate_known_success=sum(x['success'] for x in q4),
                             hard_total=len(q4h),hard_known_success=sum(x['known_only_success'] for x in q4h)),
             quartic_r5=dict(total=len(q5),lb5=sum(x['lower_bound']==5 for x in q5),
                             initial_known_fail=sum(not x['known_only_success'] for x in q5),
                             direct_node_prescreen_total=len(q5screen),
                             direct_node_prescreen_pass=sum(x['success']>0 for x in q5screen),
                             full=full),
             quintic_r5=dict(total=len(p5),lb5=sum(x['lower_bound']==5 for x in p5),
                             initial_known_fail=[x['index'] for x in p5 if x['lower_bound']==5 and not x['known_only_success']],
                             relaxed_known_pass=[x['index'] for x in p5relaxed if x['success']]),
             exclusive_successes=0)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary))
