"""Apolar conic-intersection control using only known quartic coefficients."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial as P
from completion import indices
from hybrid import refine
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'/'exclusive_star_v1'
BASIS=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2))
def decode(v):
 if isinstance(v,dict) and set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
 if isinstance(v,list):return [decode(x) for x in v]
 if isinstance(v,dict):return {k:decode(x) for k,x in v.items()}
 return v
def coefficient_parts(q):
 # q(b,c)=A c² + B(b)c + C(b)
 z,db,ec,ab2,bbc,ac2=q
 return P([ac2]),P([ec,bbc]),P([z,db,ab2])
def extract(target):
 lookup=dict(zip(indices(4),target))
 C=np.array([[lookup[(a[0]+b[0],a[1]+b[1])] for b in BASIS] for a in BASIS],dtype=float)
 _,singular,vh=np.linalg.svd(C)
 q1,q2=vh[-2:]
 A,B,C1=coefficient_parts(q1);D,E,F=coefficient_parts(q2)
 L=D*B-A*E;N=D*C1-A*F
 resultant=A*N*N-B*N*L+C1*L*L
 coef=np.asarray(resultant.coef,dtype=float)
 while len(coef)>1 and abs(coef[-1])<1e-13*np.max(np.abs(coef)):coef=coef[:-1]
 roots=np.roots(coef[::-1])
 nodes=[]
 for b in roots:
  denom=L(b)
  if abs(denom)<1e-12:continue
  c=-N(b)/denom
  if abs(b.imag)<1e-5 and abs(c.imag)<1e-5:
   nodes.append((b.real,c.real))
 return np.asarray(nodes),singular,roots

def run():
 cases=decode(json.loads((OUT/'quartic_manifest.json').read_text()))
 rows=[]
 for case in cases:
  target=np.asarray(case['target'])
  try:
   nodes,singular,roots=extract(target.real)
   fit=refine(4,target,nodes) if len(nodes)==4 else dict(success=False,reason=f'{len(nodes)}_real_nodes')
   rows.append(dict(index=case['index'],lb=case['lower_bound'],success=bool(fit['success']),
                    candidate_nodes=nodes,polynomial_relative=fit.get('polynomial_relative'),
                    fitted_nodes=fit.get('nodes'),fitted_weights=fit.get('weights'),
                    singular_values=singular,root_count=len(roots)))
  except Exception as error:
   rows.append(dict(index=case['index'],lb=case['lower_bound'],success=False,
                    error=type(error).__name__+': '+str(error)))
 (OUT/'known_only_apolar_quartics.json').write_text(json.dumps(json_ready(rows),indent=2),encoding='utf-8')
 print(json.dumps(dict(total=len(rows),success=sum(x['success'] for x in rows),
                       failures=[x['index'] for x in rows if not x['success']])),flush=True)
if __name__=='__main__':run()
