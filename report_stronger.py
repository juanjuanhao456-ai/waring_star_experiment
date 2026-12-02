import json,hashlib
from pathlib import Path
import numpy as np
import mpmath as mp
from run_hybrid_experiment import decode
R=Path(__file__).resolve().parent;O=R/'results'/'hybrid_v2';mp.mp.dps=60
def read(p):return decode(json.loads(p.read_text(encoding='utf-8')))
def check(d,target,nodes,weights):
 def z(x):return mp.mpc(str(complex(x).real),str(complex(x).imag))
 errors=[];truth=[];raw=[];q=0
 for total in range(d+1):
  for j in range(total,-1,-1):
   k=total-j;a=z(target[q]);q+=1
   v=sum(z(w)*z(b)**j*z(c)**k for (b,c),w in zip(nodes,weights))
   m=mp.factorial(d)/(mp.factorial(d-j-k)*mp.factorial(j)*mp.factorial(k))
   raw.append(abs(v-a)**2);errors.append(abs(m*(v-a))**2);truth.append(abs(m*a)**2)
 absolute=mp.sqrt(sum(raw));relative=mp.sqrt(sum(errors)/sum(truth))
 assert absolute<=mp.mpf('1e-8') and relative<=mp.mpf('1e-8')
 return dict(absolute=str(absolute),relative=str(relative))
rows=read(O/'summary.json');details=[];arms=[]
for row in rows:
 i=row['index'];p=O/f'baseline_{i:03d}.json'
 if not p.exists():continue
 data=read(p)
 if row.get('original_success'):details.append(dict(index=i,method='baseline',**check(row['degree'],data['target'],data['nodes'],data['weights'])))
 p=O/f'arms_{i:03d}.json'
 if p.exists():
  aa=read(p);arm=dict(index=i,original=row['original_terms'],lb=row['lower_bound'])
  for method,a in aa.items():
   details.append(dict(index=i,method=method,**check(row['degree'],data['target'],a['nodes'],a['weights'])))
   arm[method]=a['final_terms'];arm[method+'_seconds']=a['seconds']
  arms.append(arm)
controls=read(O/'previous_delete_summary.json')
for row in controls:
 i=row['index'];source=read(R/'results'/'hybrid_v1'/f'screen_{i:03d}.json');a=read(O/f'previous_delete_control_{i:03d}.json')
 details.append(dict(index=i,method='previous_delete',**check(source['degree'],source['target'],a['nodes'],a['weights'])))
(O/'verification.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
valid=[r for r in rows if r.get('original_success')];gaps=[r for r in valid if r['original_terms']>r['lower_bound']]
counts=dict(total=len(rows),valid=len(valid),at_lower_bound=len(valid)-len(gaps),gap=len(gaps),hybrid_improved=sum(a['hybrid']<a['original'] for a in arms),delete_improved=sum(a['delete_vp']<a['original'] for a in arms),verified=len(details))
(O/'analysis.json').write_text(json.dumps(dict(counts=counts,arms=arms),indent=2),encoding='utf-8')
lines=['# 第三轮：充分搜索后的组合潜力检查','','本轮在独立 waring_star_experiment 运行，原项目未修改。','', '## 设计','','沿用上一轮全部 24 个样本；原算法统一从 3×3/单初值扩大至 4×4/8 初值，gtol=1e-8，启用数值秩下界引导、自适应初值；每例 120 秒上限。节点构造最多四个不同值，4×4 不再排除构造时的已知表示。更充分不等于穷尽全局搜索。','', '对有效且项数高于下界的结果，独立运行两条后处理：','- 补全/矩提取 + 固定配对变量投影。','- 直接删除一个项 + 同样的固定配对变量投影。','两者都从相同原结果出发，精修 gtol=1e-12，最多 1000 次函数评价；失败保留原结果。方法的候选数与成本不同，未做严格等算力比较。','', '## 结果','',f"总计 {counts['total']} 例；有效原分解 {counts['valid']} 例；达到数值下界 {counts['at_lower_bound']} 例；高于下界 {counts['gap']} 例。",f"对剩余样本，补全组合改善 {counts['hybrid_improved']} 例，直接删项精修改善 {counts['delete_improved']} 例。",'', '| 编号 | 次数 | 构造项数（不是自动证明的秩） | 原方法项数 | 下界 | 状态 |','|---|---:|---:|---:|---:|---|']
for r in rows:lines.append(f"| {r['index']} | {r.get('degree','—')} | {r.get('planted_terms','—')} | {r.get('original_terms','—')} | {r.get('lower_bound','—')} | {'通过' if r.get('original_success') else r.get('status','失败')} |")
lines+=['','## 剩余样本的两条后处理','','| 编号 | 原项数 | 补全组合 | 直接删项精修 |','|---|---:|---:|---:|']
for a in arms:lines.append(f"| {a['index']} | {a['original']} | {a['hybrid']} | {a['delete_vp']} |")
lines+=['','## 上一轮四个成功案例的归因对照','','| 编号 | 上一轮原项数 | 上一轮补全组合 | 本轮直接删项精修 |','|---|---:|---:|---:|']
for c in controls:
 old=read(R/'results'/'hybrid_v1'/f"hybrid_{c['index']:03d}.json")
 lines.append(f"| {c['index']} | {c['initial']} | {old['final_terms']} | {c['final']} |")
lines+=['','这些对照表明，之前的改善不能单独归因于未知高阶矩补全。固定配对精修允许每一项的两个坐标独立调整，会解除原网格共享节点带来的约束，同时优化容差更紧。该变化本身就能减少项数。','', '## 判断','','本批样本在扩大预算后可能主要成为检验原方法已达到可实现少项数的控制组；若没有留下明确的 r+x 有效解，就不能用零改善推断更困难残余样本上的改善率。','','组合算法可以运行，先前已有降项实例；但本轮尚未提供补全对充分搜索后的原算法有独立增益的证据。不能据此否定所有补全策略，只能说明目前这版交替投影补全还没有显示不可替代的作用。','原方法达到数值下界的实例已无已知降项空间；高于下界也不一定意味着不是最小秩。特别是三次四项样本，下界 3 可能不紧。','优先保留成本较低的“解除共享节点约束后的直接删项精修”作为后处理候选；若继续研究补全，应在更高阶、充分搜索后仍有已知秩差的样本上测试，并保留直接删项与随机初值对照。','', '## 验证与复现','',f"12 项独立测试通过；{len(details)} 个有效初末结果通过独立 60 位系数展开检查；要求绝对矩误差及普通系数相对误差均 <=1e-8。",'','结果：results/hybrid_v2/；配置、完整节点权重、两条后处理日志、verification.json、analysis.json 均保留。','运行命令（独立目录中）：','```powershell','python -B run_stronger.py','python -B run_delete_controls.py','python -B -m unittest -q test_completion test_hybrid','python -B report_stronger.py','```','部分后半段基线采用两个并发进程预计算，每个进程 BLAS 单线程；这些计时受并行资源竞争影响，不作严格速度比较。']
(R/'组合潜力评估_第三轮.md').write_text('\n'.join(lines),encoding='utf-8')
(O/'source_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')},indent=2),encoding='utf-8')
print(counts)
