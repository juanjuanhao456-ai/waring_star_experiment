"""High-precision independent checks; record all denominators and attribution."""
from pathlib import Path
import hashlib
import json
import mpmath as mp
import numpy as np
from run_hybrid_experiment import decode
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'hybrid_v1'
mp.mp.dps=70


def read(name):return decode(json.loads((OUT/name).read_text(encoding='utf-8')))


def high_precision_verify(degree,target,nodes,weights):
    def number(x):
        z=complex(x)
        return mp.mpc(str(z.real),str(z.imag))
    factors=[(number(b),number(c)) for b,c in nodes]
    weights=[number(w) for w in weights]
    expected=[];actual=[];index=0
    for total in range(degree+1):
        for j in range(total,-1,-1):
            k=total-j
            multiplier=mp.factorial(degree)/(mp.factorial(degree-j-k)*mp.factorial(j)*mp.factorial(k))
            expected.append(multiplier*number(target[index]));index+=1
            actual.append(multiplier*sum(w*b**j*c**k for (b,c),w in zip(factors,weights)))
    error=mp.sqrt(sum(abs(a-b)**2 for a,b in zip(actual,expected)))
    norm=mp.sqrt(sum(abs(v)**2 for v in expected))
    absolute_moment=mp.sqrt(sum(abs(
        sum(w*b**j*c**(total-j) for (b,c),w in zip(factors,weights))-number(target[q]))**2
        for q,(total,j) in enumerate((total,j) for total in range(degree+1) for j in range(total,-1,-1))))
    return dict(precision_digits=70,polynomial_relative=str(error/norm),
                moment_absolute=str(absolute_moment),success=bool(error/norm<=mp.mpf('1e-8') and absolute_moment<=mp.mpf('1e-8')))


screen=read('screen_summary.json')
rescue=read('rescue_summary.json')
reductions=read('reduction_summary.json')
checks=[];stage_details=[]
for row in reductions:
    i=row['index'];source=read(f'screen_{i:03d}.json');result=read(f'hybrid_{i:03d}.json')
    target=source['target'];degree=source['degree']
    before=high_precision_verify(degree,target,source['original_nodes'],source['original_weights'])
    after=high_precision_verify(degree,target,result['nodes'],result['weights'])
    assert before['success'] and after['success']
    if not result['reduced']:
        np.testing.assert_array_equal(result['nodes'],source['original_nodes'])
        np.testing.assert_array_equal(result['weights'],source['original_weights'])
    checks.append(dict(index=i,reduced=result['reduced'],before=before,after=after))
    for step in result['steps']:
        for a in step['attempts']:
            h=a['proposal']['completed_moments']
            np.testing.assert_array_equal(h[:len(target)],target)
        if step['success']:
            independent=high_precision_verify(degree,target,step['nodes'],step['weights'])
            assert independent['success']
            last=step['attempts'][-1]
            stage_details.append(dict(index=i,target=step['target'],start=step['accepted_start'],
                iteration=step['accepted_iteration'],before_polish=last['proposal']['recovery'].get('polynomial_relative_error'),
                after_polish=step['validation']['polynomial_relative'],independent=independent))

# Recheck all 56 accepted rescue candidates independently, not just headlines.
rescue_checked=0
for row in rescue:
    payload=read('rescue_'+row['case']+'.json');case=payload['case']
    # use original first-round observed inputs stored inside each initial completion
    original=decode(json.loads((ROOT/'results'/'pilot_v1'/(row['case']+'.json')).read_text()))
    count=(case['degree']+1)*(case['degree']+2)//2
    target=original['attempts'][0]['initial_moments'][:count]
    for a in payload['attempts']:
        if a.get('before',{}).get('success'):
            assert a.get('after',{}).get('success'), 'Previously verified candidate regressed'
        if a.get('after',{}).get('success'):
            v=high_precision_verify(case['degree'],target,a['after']['nodes'],a['after']['weights'])
            assert v['success'];rescue_checked+=1

config=dict(date='2026-10-13',stage_a='all 60 saved pilot_v1 completions, no new initializations',
    stage_b_cases=24,case_seed='314159+index',original_seed='271828+index',
    degree_planted_cycle=[[3,3],[3,4],[4,3],[4,4]],nodes='uniform[-0.9,0.9]',
    weights='uniform[0.4,1.5]; first weight negative when index%3==2',
    original=dict(max_m=3,max_n=3,n_starts=1,optimizer_gtol=1e-8,
                  residual_tol=1e-8,catalecticant_guided_pruning=True,adaptive_multistart=True),
    hybrid=dict(target='r-1 descending, stop on first unsuccessful target or numerical lower bound',
        completion_seed='161803+index',starts=3,checkpoints=[0,10,50,200,1000],
        initial='moments from verified original decomposition; perturb unknown moments only',
        vp='original fixed-support implementation; k diagonal pairs; max_nfev=1000; gtol=1e-12',
        acceptance='absolute moment error <=1e-8 AND ordinary coefficient relative error <=1e-8',
        failure='preserve last verified result'),
    interpretation='exploratory, original uses restricted search budget; not a superiority test')
(OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
(OUT/'independent_verification.json').write_text(json.dumps(json_ready(dict(
    precision_digits=70,reductions=checks,accepted_stages=stage_details,rescue_candidates_verified=rescue_checked)),indent=2),encoding='utf-8')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}
(OUT/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')

valid=sum(r.get('original_success',False) for r in screen)
improved=[r for r in reductions if r['reduced']]
before=sum(r['before_success'] for r in rescue);after=sum(r['after_success'] for r in rescue)
lines=[
'# 补全与变量投影结合实验：第二轮',
'',
'日期：2026-10-13。独立目录：`waring_star_experiment`。原项目源码未修改。',
'',
'## 主要结果',
'',
f'组合路线已得到实际的项数减少：在 {len(screen)} 个预设小样本中，原算法 {valid} 个返回有效分解；其中 {len(reductions)} 个项数高于数值下界，进入降项实验；{len(improved)} 个成功减少项数。',
'',
'| 样本编号（从 0 开始） | 次数 | 原算法项数 | 组合后项数 | 数值秩下界 | 最终普通系数相对误差 |',
'|---|---:|---:|---:|---:|---:|',
]
for r in improved:
    lines.append(f"| {r['index']} | {r['degree']} | {r['original_terms']} | {r['final_terms']} | {r['lower_bound']} | {r['final_validation']['polynomial_relative']:.3e} |")
lines += ['',
'这是组合流程在这批小样本上的可行性证据。原算法使用单初值、最大 3×3 网格，给组合步骤留下进一步改进的空间；未测试增加原算法预算后是否也能取得相同结果，不据此声称组合优于充分运行的原方法。',
'',
'## A：补全候选交给变量投影精修',
'',
'直接使用第一轮保存的全部 60 个候选。节点来自补全恢复，不使用构造样本时的真实节点。',
'精修调用原项目的固定支撑变量投影：k 个候选节点对应 k 个配对，支撑为 (i,i)，并不重新引入 k×k 个有效项。',
'两组节点都允许独立调整；仅拟合原多项式已知系数，不约束精修后继续保持候选高阶矩。',
'',
f'- 统一按原算法的绝对矩误差与普通系数相对误差判据：精修前 {before}/60，精修后 {after}/60。',
f'- {after-before} 个此前不合格候选变为合格；没有已合格候选退化为不合格。',
'- 按样本至少一次成功：8/10 提高到 10/10。第一轮的 7/10 是更严格的“整个补全一致”口径，不能直接拿来比较。',
'- 四次四项例从 0/6 到 6/6；接近节点例从 0/6 到 2/6；二次例和共享节点例分别从 3/6 到 6/6。',
'',
'## B：从原算法有效分解出发，继续降项',
'',
'流程：原算法 → 验证 r 项结果 → 由该结果构造高阶矩 → 尝试 k=r-1 的低秩补全 → 在迭代 0/10/50/200/1000 提取实节点候选 → 固定 k 个配对进行变量投影 → 双误差检查。',
'成功则更新结果并继续尝试 k-1；本轮失败则保留此前结果并停止。最多三个补全初值，后两个只扰动未知矩。',
'',
'| 样本 | 原项数 | 最终项数 | 是否减少 |',
'|---|---:|---:|---|']
for r in reductions:
    lines.append(f"| {r['index']} | {r['original_terms']} | {r['final_terms']} | {'是' if r['reduced'] else '否，保留原结果'} |")
lines += ['',
'项数高于数值下界不代表一定还能减少。比如一般三次四项样本的 Catalecticant 下界只有 3，实际最小秩可能仍为 4；本次未给这些失败目标做不可行性证明。',
'',
'## 哪些改善确实发生在补全迭代之后',
'',
'| 样本 | 接受的目标项数 | 补全初值编号 | 接受候选的迭代步 | 精修前普通系数相对误差 | 精修后误差 |',
'|---|---:|---:|---:|---:|---:|']
for s in stage_details:
    lines.append(f"| {s['index']} | {s['target']} | {s['start']} | {s['iteration']} | {s['before_polish']:.3e} | {s['after_polish']:.3e} |")
lines += ['',
'样本 8 最贴合本次想法：原算法得到 5 项；目标 4 项时，迭代 0/10/50/200 的候选均未通过实节点恢复筛选；迭代 1000 后可提取节点，但直接重构相对误差约 1.11e-3。变量投影将其精修至约 9.42e-14，成为有效四项分解；随后再次提取和精修，最终得到三项分解。',
'',
'其他若干成功步骤发生在迭代 0：由原分解的矩提取较少节点，再精修就成功，没有先改变未知矩。因此这些结果支持“矩提取+变量投影”的作用，不能都归功于低秩补全迭代。',
'',
'这仍没有隔离补全相对于随机节点初值、直接删项精修等方式的独立增益；本轮目的只是验证两种方法能否接起来工作。',
'',
'## 验证',
'',
'- 新增 5 项检查全部通过：配对数保持、无效原解拒绝、失败回退、补全保持已知矩、未完成补全的候选可精修。',
f'- 用独立 70 位高精度计算重新展开所有 {len(reductions)} 个降项实验的初末分解、全部 {len(stage_details)} 个接受阶段，以及 {rescue_checked} 个精修成功候选；均满足绝对矩误差和普通系数相对误差 <=1e-8。',
'- 每个保存的补全检查点的已知矩均与输入逐元素相同。失败案例的节点和权重与原有效结果完全一致。',
'- 5→3 的两例达到输入的数值秩下界；9→7 的两例未达到下界 4，不称为最小分解。',
'- 这里仍是浮点容差意义的分解，没有把数值下界当作严格符号证书。',
'',
'## 文件与复现',
'',
'本轮完整结果在 `results/hybrid_v1/`：',
'',
'- `screen_summary.json`：全部 24 例，包括原算法失败例。',
'- `reduction_summary.json`：11 例进入降项的结果。',
'- `hybrid_008.json`：代表性 5→4→3 路径、补全检查点、精修前后节点及权重。',
'- `rescue_summary.json`：第一轮 60 个候选的精修统计。',
'- `independent_verification.json`：70 位独立重构验证。',
'- `config.json`、`source_sha256.json`：参数与源代码校验值。',
'',
'```powershell',
'python -B -m unittest -v test_hybrid',
'python -B run_hybrid_experiment.py --stage rescue',
'python -B run_hybrid_experiment.py --stage screen --limit 24',
'python -B report_hybrid.py',
'```',
'',
'复现时先备份本轮 results/hybrid_v1，当前脚本按固定文件名保存结果，会覆盖同名本轮文件。第一轮 pilot_v1 不会改动。',
]
(ROOT/'组合实验报告_第二轮.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(dict(screen_cases=len(screen),original_valid=valid,eligible=len(reductions),
                     reduced=len(improved),rescue_before=before,rescue_after=after,
                     accepted_reduction_steps=len(stage_details),independently_verified_rescues=rescue_checked)))
