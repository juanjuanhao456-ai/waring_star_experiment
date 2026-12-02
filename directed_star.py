"""Optimize only unobserved moments toward a target Hankel rank.

The original polynomial coefficients remain fixed. Recovery and VP validate
the result independently; low Hankel rank alone is never counted as success.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from completion import HankelLayout,indices,moments,recover
from hybrid import refine,verify
from run_experiment import json_ready

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'/'directed_gap_v1'

def decode(v):
    if isinstance(v,dict):
        if set(v)=={'real','imag'}:return complex(v['real'],v['imag'])
        return {k:decode(x) for k,x in v.items()}
    if isinstance(v,list):return [decode(x) for x in v]
    return v

def rank_tail(layout,h,k):
    H=layout.matrix(h)
    s=np.linalg.svd(H,compute_uv=False)
    return float(np.linalg.norm(s[k:])/max(np.linalg.norm(s),1e-300))

def proposal(layout,h,target,k,label,step,elapsed):
    start=time.perf_counter()
    item=dict(label=label,step=step,tail=rank_tail(layout,h,k),
              star_distance=float(np.linalg.norm(h[layout.known_count:]-initial_star)),
              known_max_error=float(np.max(np.abs(h[:layout.known_count]-target))))
    try:
        rec=recover(layout,h,k,target)
        item.update(recovery_reason=rec['reason'],recovery_success=bool(rec['success']),
                    recovery_error=rec.get('polynomial_relative_error'))
        if 'nodes' in rec:
            fit=refine(layout.degree,target,rec['nodes'],max_nfev=1000)
            item.update(success=bool(fit['success']),
                        polynomial_relative=fit.get('polynomial_relative'),
                        moment_absolute=fit.get('moment_absolute'),
                        nodes=fit.get('nodes'),weights=fit.get('weights'),nfev=fit.get('nfev'))
        else:item['success']=False
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
        item.update(success=False,error=type(error).__name__+': '+str(error))
    item['candidate_seconds']=time.perf_counter()-start
    item['search_seconds']=elapsed
    return item

def evaluate_case(index):
    path=OUT/f'case_{index}.json'
    data=decode(json.loads(path.read_text(encoding='utf-8')))
    d=data['degree'];target=np.asarray(data['target']);nodes=np.asarray(data['nodes']);weights=np.asarray(data['weights'])
    k=data['lower_bound']
    if not data['success'] or len(weights)<=k:
        result=dict(index=index,eligible=False,reason='original_not_valid_or_at_bound')
        (OUT/f'evaluation_{index}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result),flush=True);return
    if np.max(np.abs(target.imag))>1e-12 or np.max(np.abs(weights.imag))>1e-10:
        raise ValueError('This real-star optimizer requires real moment data')
    t=max((d+2)//2+1,3)
    while len(indices(t-1))<k:t+=1
    if t>d:raise ValueError('order exceeds original rectangular matrix')
    layout=HankelLayout(d,t)
    h0=moments(nodes,weights,2*t).real
    target=target.real
    h0[:layout.known_count]=target
    global initial_star
    initial_star=h0[layout.known_count:].copy()
    init_check=verify(d,target,nodes,weights)
    checks=(0,50,200,1000)
    trials=[]
    trials.append(proposal(layout,h0,target,k,'unchanged',0,0.))
    # Analytic gradient of half the squared distance to rank-k matrices.
    scale=np.maximum(1.,np.abs(initial_star))
    normalizer=max(float(np.linalg.norm(layout.matrix(h0))**2),1.)
    flat=layout.entry.ravel()
    def loss(z):
        h=h0.copy();h[layout.known_count:]=initial_star+scale*z
        H=layout.matrix(h)
        u,s,vh=np.linalg.svd(H,full_matrices=False)
        residue=H-(u[:,:k]*s[:k])@vh[:k,:]
        objective=.5*float(np.sum(residue**2))/normalizer
        full_grad=np.bincount(flat,weights=residue.ravel(),minlength=len(h))
        grad=full_grad[layout.known_count:]*scale/normalizer
        return objective,grad
    z=np.zeros(len(initial_star));started=time.perf_counter();nfev=0
    for step,previous in ((50,0),(200,50),(1000,200)):
        fit=minimize(loss,z,jac=True,method='L-BFGS-B',
                     options=dict(maxiter=step-previous,ftol=1e-15,gtol=1e-12,maxls=30))
        z=fit.x;nfev+=fit.nfev
        h=h0.copy();h[layout.known_count:]=initial_star+scale*z
        item=proposal(layout,h,target,k,'directed',step,time.perf_counter()-started)
        item.update(objective=float(fit.fun),optimizer_nfev=nfev,optimizer_message=str(fit.message))
        trials.append(item)
    # Original alternating projections at exactly the same checkpoints.
    h=h0.copy();started=time.perf_counter()
    for step in range(1,max(checks)+1):
        H=layout.matrix(h);u,s,vh=np.linalg.svd(H,full_matrices=False)
        h=layout.project_hankel((u[:,:k]*s[:k])@vh[:k,:],target).real
        if step in checks[1:]:trials.append(proposal(layout,h,target,k,'alternating',step,time.perf_counter()-started))
    # Same number of downstream candidates as the directed arm, matched distances.
    rng=np.random.default_rng(20261014+index)
    for directed in [x for x in trials if x['label']=='directed']:
        delta=rng.normal(size=len(initial_star))
        delta*=directed['star_distance']/max(np.linalg.norm(delta),1e-300)
        h=h0.copy();h[layout.known_count:]=initial_star+delta
        trials.append(proposal(layout,h,target,k,'random',directed['step'],0.))
    result=dict(index=index,eligible=True,case_id=data['case_id'],degree=d,
                original_terms=len(weights),target_terms=k,order=t,
                original_check=init_check,initial_tail=rank_tail(layout,h0,k),
                known_count=layout.known_count,unknown_count=len(initial_star),
                target=target,initial_moments=h0,trials=trials)
    (OUT/f'evaluation_{index}.json').write_text(json.dumps(json_ready(result),indent=2),encoding='utf-8')
    print(json.dumps(dict(index=index,R=len(weights),r=k,
        successful=[(x['label'],x['step']) for x in trials if x['success']],
        tails=[(x['label'],x['step'],x['tail']) for x in trials if x['label']!='random'])),flush=True)

if __name__=='__main__':evaluate_case(int(sys.argv[1]))
