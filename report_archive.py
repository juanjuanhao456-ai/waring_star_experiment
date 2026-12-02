import json
from pathlib import Path
import numpy as np
from run_hybrid_experiment import decode
# Reuse the independently implemented high-precision check, after generating
# the stronger-baseline report; its top-level audit is intentionally rerun.
from report_stronger import check
R=Path(__file__).resolve().parent;O=R/'results'/'archive_residual_v1'
rows=[];checks=[]
for i in range(4):
 p=O/f'case_{i}.json'
 if not p.exists():
  rows.append(dict(index=i,error='missing or timeout'));continue
 a=decode(json.loads(p.read_text()));d=a['degree'];target=a['target']
 if a['baseline_validation']['success']:checks.append(dict(index=i,mode='baseline',**check(d,target,a['nodes'],a['weights'])))
 row=dict(index=i,case_id=a['case_id'],archived=int(a['archive_row']['recovered_nnz']),baseline=a['baseline_terms'],lower_bound=a['lower_bound'],baseline_seconds=a['baseline_seconds'],arms={})
 for mode,b in a['arms'].items():
  checks.append(dict(index=i,mode=mode,**check(d,target,b['nodes'],b['weights'])))
  row['arms'][mode]=dict(terms=b['final_terms'],seconds=b['seconds'],error=b['validation']['polynomial_relative'])
  if mode=='hybrid':
   row['accepted_iterations']=[s.get('accepted_iteration') for s in b['steps'] if s['success']]
   for s in b['steps']:
    if s['success']:checks.append(dict(index=i,mode='hybrid_stage',**check(d,target,s['nodes'],s['weights'])))
 rows.append(row)
(O/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
(O/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
lines=['# 正式归档残余样本补测','','选择规则：正式 G1 归档中，按原文件顺序取最前四个“成功且返回项数大于构造项数”的样本，没有按补全结果筛选。四例均为三次三项、近邻节点；不能代表全部次数和困难类型。','','复现采用各例原搜索上限、原 case_seed、8 初值、gtol=1e-12、残差阈值 1e-8、秩下界引导和自适应初值。成功原解不触发失败重试，与归档政策一致。只读原归档，未更改。','','|编号|归档项数|本地复现项数|补全/矩提取+精修|直接删项+精修|组合重构相对误差|','|---|---:|---:|---:|---:|---:|']
for r in rows:
 if 'error' in r:lines.append(f"|{r['index']}|—|—|—|—|未完成|");continue
 h=r['arms'].get('hybrid',{});v=r['arms'].get('delete_vp',{})
 lines.append(f"|{r['index']}|{r['archived']}|{r['baseline']}|{h.get('terms','已达下界，未执行')}|{v.get('terms','未执行')}|{h.get('error','—')}|")
lines+=['','## 归因与限制','','这张表直接检验成熟原算法的已知余量；本地复现可能因平台数值行为得到不同项数，若已达到三项，不再人为制造余量。','成功下降说明矩提取/补全与变量投影可以组合，但必须进一步查看接受时的迭代步。迭代 0 意味着没有先改变未知矩，改善来自按目标秩提取候选节点和精修，而非星号迭代本身。','','接受的补全迭代步：']
for r in rows:lines.append(f"- 样本 {r['index']}：{r.get('accepted_iterations',[])}")
lines+=['','两条路径的候选数量和运行时间不同，不能据此宣称等预算优势。直接删项按小权重优先、接受第一种达标删除，不穷举所有删除路径。','此外仍需对比随机候选和“不迭代、仅矩提取”的消融，才能分离改变星号的独立收益。',f'独立 60 位系数验证通过 {len(checks)} 个初末/阶段结果，容差为绝对矩误差和普通系数相对误差均 <=1e-8。','','## 复现','```powershell','python -B run_archive_residual.py','python -B report_archive.py','```','全部输入、参数、候选与重构数据保存于 results/archive_residual_v1。']
(R/'正式残余样本补测.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(rows))
