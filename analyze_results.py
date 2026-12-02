"""Independent release checks and readable Chinese pilot report."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import sympy as sp
from completion import HankelLayout, moments, recover, indices
from run_experiment import cases, json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'pilot_v1'


def decode(value):
    if isinstance(value,dict):
        if set(value)=={'real','imag'}:
            return complex(value['real'],value['imag'])
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value


rows=[]
details=[]
for case in cases():
    data=decode(json.loads((OUT/(case['name']+'.json')).read_text(encoding='utf-8')))
    layout=HankelLayout(case['degree'],data['summary']['hankel_order'])
    target=moments(case['nodes'],case['weights'],case['degree'])
    attempts=[]
    for a in data['attempts']:
        h=np.asarray(a['completed_moments'])
        np.testing.assert_array_equal(h[:len(target)],target)
        diagnostics=recover(layout,h,data['summary']['target_terms'],target)
        attempts.append(diagnostics)
    nstrict=sum(a['success'] for a in attempts)
    nvalid=sum(a.get('decomposition_verified',False) for a in attempts)
    row=dict(case=case['name'],supplied_terms=len(case['weights']),target=data['summary']['target_terms'],
             completion_verified_starts=nstrict,coefficient_verified_starts=nvalid,
             starts=len(attempts),known_entries_unchanged=True)
    rows.append(row)
    details.append(dict(case=case['name'],recoveries=attempts))

# Exact rational verification of the quadratic input and its minimum rank.
case=next(c for c in cases() if c['name']=='quadratic_four_to_three')
x,y,z=sp.symbols('x y z')
rn=[tuple(sp.Rational(str(v)) for v in pair) for pair in case['nodes']]
rw=[sp.Rational(str(v)) for v in case['weights']]
exact_poly=sp.Poly(sp.expand(sum(w*(x+b*y+c*z)**2 for (b,c),w in zip(rn,rw))),x,y,z)
matrix=sum((w*sp.Matrix([1,b,c])*sp.Matrix([1,b,c]).T for (b,c),w in zip(rn,rw)),sp.zeros(3))
assert matrix.rank()==3
qd=next(d for d in details if d['case']==case['name'])
best=min((r for r in qd['recoveries'] if r['success']),key=lambda r:r['polynomial_relative_error'])
nodes=np.asarray(best['nodes']);weights=np.asarray(best['weights'])
reconstructed=sp.Poly(sp.expand(sum(complex(w)*(x+complex(b)*y+complex(c)*z)**2
                                  for (b,c),w in zip(nodes,weights))),x,y,z)
exact_coeff=np.array([complex(exact_poly.coeff_monomial(x**(2-j-k)*y**j*z**k)) for j,k in indices(2)])
new_coeff=np.array([complex(reconstructed.coeff_monomial(x**(2-j-k)*y**j*z**k)) for j,k in indices(2)])
independent_error=float(np.linalg.norm(new_coeff-exact_coeff)/np.linalg.norm(exact_coeff))
assert independent_error < 1e-8
qcheck=dict(exact_polynomial=str(exact_poly.as_expr()),exact_quadratic_rank=3,
            exact_quadratic_determinant=str(matrix.det()),independent_symbolic_expansion_error=independent_error,
            recovered_nodes=nodes,recovered_weights=weights)

# Recovery-only oracle controls: use a sufficiently large interior basis even
# for deliberately overcomplete supplied representations; never feed to AP.
oracle=[]
for case in cases():
    t=max((case['degree']+2)//2,len(case['weights']))
    layout=HankelLayout(case['degree'],t)
    result=recover(layout,moments(case['nodes'],case['weights'],2*t),len(case['weights']),
                   moments(case['nodes'],case['weights'],case['degree']))
    oracle.append(dict(case=case['name'],success=result['success'],reason=result['reason']))
assert all(c['success'] for c in oracle)

(ROOT/'results'/'verification.json').write_text(json.dumps(json_ready(dict(
    summary=rows,recovery_details=details,quadratic_check=qcheck,oracle_controls=oracle)),indent=2),encoding='utf-8')

comparison_path=ROOT/'results'/'original_comparison.json'
comparison=json.loads(comparison_path.read_text()) if comparison_path.exists() else []
strict=sum(r['completion_verified_starts']>0 for r in rows)
valid=sum(r['coefficient_verified_starts']>0 for r in rows)
lines=[
'# Hankel 结构化补全探索实验：第一轮',
'',
'日期：2026-10-13。独立目录：`waring_star_experiment`。原项目未修改。',
'',
'## 结论',
'',
f'- 10 个确定性小样本、每例 6 个盲初值、每初值最多 3000 次迭代：{strict}/10 通过完整补全与分解检查。',
f'- {valid}/10 至少提取出一个通过原系数重构检查的分解。此口径与“补全成功”不同，不能混用。',
'- 二次实例从提供的 4 项表示变为 3 项，已独立展开验证。原方法在对照中同样得到 3 项，因此不能声称新方法优于原方法。',
'- 三次三项、四次四项和接近节点样本显示交替投影可能停滞；这是给定初值和预算下的结果，不是不可能性证明。',
'',
'## 实验方法与边界',
'',
'令已知矩 h_ij=a_ij（i+j<=d），构造 H[alpha,beta]=h[alpha+beta]，未知高阶矩自由补全。',
'每步先截断 SVD 至目标秩，再按相同指数求平均恢复 Hankel 结构，并将已知矩精确恢复。',
'目标秩取输入系数的 Catalecticant 数值下界；这 10 例的目标均与该下界一致，不向优化器提供真实节点、权重或真实高阶矩。',
'第一个初值的未知矩为零，另外五个为随机值。没有正半定约束，允许负权重和复权重；恢复阶段要求实节点。',
'需补充到 2t 阶矩；这是扩展的多元 Hankel 补全，不是只改原 (d+1)×(d+1) 矩形内的星号。',
'没有用节点非线性拟合或原求解器修补新方法的输出。',
'',
'完整成功要求：归一化系数相对误差和普通系数相对误差均 <=1e-8，恢复分解与整个补全的相对误差 <=1e-6，并通过乘法矩阵交换性、共同特征基检查。',
'每次恢复均保存内层/扩展矩阵奇异值、秩阈值、基条件数和各项误差。这里是数值结构检查，不是符号平坦延拓证书。',
'原算法采用绝对矩误差与相对普通系数误差。本次新方法采用相对误差，二者误差口径不同，不能直接作为正式公平性能比较。',
'',
'## 逐例结果',
'',
'| 样本 | 提供项数 | 目标项数 | 完整成功初值/6 | 仅按原系数验证初值/6 |',
'|---|---:|---:|---:|---:|',
]
for r in rows:
    lines.append(f"| {r['case']} | {r['supplied_terms']} | {r['target']} | {r['completion_verified_starts']} | {r['coefficient_verified_starts']} |")
lines += ['',
'三次三项样本尤其值得区分：可以提取出正确的三项分解，但迭代的未知高阶矩没有与该分解一致，因此不能称为补全收敛。该例恢复所需的低阶移位矩本身已由输入确定。',
'',
'## 4 项减少至 3 项的具体实例',
'',
'输入：',
'',
'f=(x-0.8y-0.4z)^2+0.7(x+0.6y-0.7z)^2+1.3(x+0.3y+0.9z)^2+0.8(x-0.4y+0.5z)^2。',
'',
'展开为：`'+str(exact_poly.as_expr())+'`。',
'',
'恢复出的三项（下列显示值仅供阅读，完整精度保存在 verification.json）：',
'',
]
for i,((b,c),w) in enumerate(zip(nodes,weights),1):
    lines.append(f'{i}. {w.real:.12g} × (x {b.real:+.12g}y {c.real:+.12g}z)^2')
lines += ['',f'独立符号展开比较的普通系数相对误差：{independent_error:.6e}。',
f'输入二次型的精确有理矩阵秩为 3，行列式为 {matrix.det()}，提供严格的 3 项下界；数值输出在容差内达到此下界。',
'',
'## 与原方法的小规模对照',
'',
'原方法：读取原项目源码，2 个初值，gtol=1e-8，残差阈值 1e-8，启用秩下界引导和自适应初值；每例最多 30 秒。',
'搜索上限由输入数值下界确定，最多 4×4；新方法每例 6 个矩初值。预算和初始化方式不同，此表只作能力检查，不作速度优劣结论。',
'',
'| 样本 | 原方法状态 | 项数 | 普通系数相对误差 |',
'|---|---|---:|---:|']
for r in comparison:
    lines.append(f"| {r['case']} | {r.get('status','成功' if r['success'] else '失败')} | {r.get('nnz','—')} | {r.get('polynomial_error','—')} |")
lines += ['',
'## 验证与文件',
'',
'- 7 项独立测试通过：矩分解恒等式、投影保持已知值、实/负/复权重及共享节点恢复、已知下界以下不误接受、符号系数交叉检查等。',
'- 10 个“真实补全”恢复控制均通过。这些控制只验证恢复模块，没有作为盲补全初值。初始 pilot JSON 中两个 oracle=false 是初始基维数不足，单列控制扩大基后通过；未篡改原始日志。',
'- 所有 60 个最终补全的已知矩与输入逐元素完全相同。',
'- 9 个低于目标的额外控制均未获完整成功，且这 9 个目标均低于输入的数值下界。',
'- `results/pilot_v1/`：配置、样本、每初值历史、初末矩、恢复诊断、CSV 汇总。',
'- `results/verification.json`：重新核验结果、独立展开、完整三项参数、真实补全控制。',
'- `results/original_comparison.json`：原方法对照。',
'- `completion.py`、`run_experiment.py`、`test_completion.py`、`compare_original.py`、`analyze_results.py`：完整可复现代码。',
'',
'## 复现命令',
'',
'工作目录为独立实验目录，借用原项目已安装的 Python 环境，不修改其源码或依赖。新的 run-name 必须尚不存在，以免覆盖证据。',
'',
'```powershell',
'python -B -m unittest -v test_completion',
'python -B run_experiment.py --run-name pilot_repeat --starts 6 --iterations 3000',
'python -B compare_original.py',
'python -B analyze_results.py',
'```',
'',
'## 下一步',
'',
'优先研究交替投影在失败例上的停滞原因、初始化及结构约束，而不是立即扩大样本规模。若要声称比原算法更少项，必须找到原算法返回较多项、新方法返回较少项、且两者均通过独立重构的同一输入。当前尚无这类证据。',
]
(ROOT/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}
(ROOT/'results'/'source_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
print(json.dumps(dict(complete_cases=strict,coefficient_verified_cases=valid,
                     quadratic_independent_error=independent_error,oracle_controls_passed=len(oracle))))
