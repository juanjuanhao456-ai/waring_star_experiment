"""Paired star and direct-node controls for a saved rank-five quartic."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from completion import HankelLayout, indices, moments, recover
from hybrid import refine
from run_experiment import json_ready

OUT = Path(__file__).resolve().parent/'results'/'exclusive_star_v1'
def decode(v):
    if isinstance(v,dict) and set(v)=={'real','imag'}: return complex(v['real'],v['imag'])
    if isinstance(v,list): return [decode(x) for x in v]
    if isinstance(v,dict): return {k:decode(x) for k,x in v.items()}
    return v
def load(i,family):
    return decode(json.loads((OUT/f'{family}_original_{i:02d}_starts16.json').read_text()))
def save(name,obj):
    (OUT/name).write_text(json.dumps(json_ready(obj),indent=2),encoding='utf-8')

def nodes_control(i,family):
    data=load(i,family); d=data['degree']; target=np.asarray(data['target']);nodes=np.asarray(data['nodes']).real
    weights=np.asarray(data['weights']).real;k=5;R=len(nodes)
    rng=np.random.default_rng(20261080+i)
    trials=[]
    def trial(label,candidate):
        started=time.perf_counter()
        try:
            fit=refine(d,target,candidate,max_nfev=1200)
            rec=dict(label=label,success=bool(fit['success']),
                     error=fit.get('polynomial_relative'),nfev=fit.get('nfev'),
                     seconds=time.perf_counter()-started)
            if fit['success']:
                rec.update(nodes=fit['nodes'],weights=fit['weights'])
        except Exception as error:
            rec=dict(label=label,success=False,error=type(error).__name__+': '+str(error))
        trials.append(rec)
        return rec['success']
    order=np.argsort(-np.abs(weights))
    trial('top5_old',nodes[order[:k]])
    for j in range(40):
        subset=rng.choice(R,size=k,replace=False)
        trial(f'old_subset_{j}',nodes[subset])
    for j in range(80):
        trial(f'uniform_nodes_{j}',rng.uniform(-1.25,1.25,(k,2)))
    save(f'{family}_node_controls_{i:02d}.json',dict(index=i,R=R,r=k,trials=trials))
    print(json.dumps(dict(index=i,total=len(trials),success=sum(a['success'] for a in trials))),flush=True)

def directed(i,family):
    data=load(i,family); d=data['degree']; target=np.asarray(data['target']).real
    nodes=np.asarray(data['nodes']).real;weights=np.asarray(data['weights']).real
    k=5;t=3;layout=HankelLayout(d,t)
    h0=moments(nodes,weights,2*t).real;h0[:layout.known_count]=target
    base=h0[layout.known_count:].copy();scale=np.maximum(1.,np.abs(base))
    flat=layout.entry.ravel();normalizer=max(float(np.linalg.norm(layout.matrix(h0))**2),1.)
    def loss(z):
        h=h0.copy();h[layout.known_count:]=base+scale*z
        H=layout.matrix(h);u,s,vh=np.linalg.svd(H,full_matrices=False)
        residue=H-(u[:,:k]*s[:k])@vh[:k,:]
        obj=.5*float(np.sum(residue**2))/normalizer
        g=np.bincount(flat,weights=residue.ravel(),minlength=len(h))[layout.known_count:]*scale/normalizer
        return obj,g
    def evaluate(z):
        h=h0.copy();h[layout.known_count:]=base+scale*z
        rec=recover(layout,h,k,target)
        result=dict(recovery_reason=rec['reason'],recovery_error=rec.get('polynomial_relative_error'),
                    rank_objective=loss(z)[0],success=False)
        if 'nodes' in rec:
            fit=refine(d,target,rec['nodes'],max_nfev=1200)
            result.update(success=bool(fit['success']),polynomial_relative=fit.get('polynomial_relative'),
                          moment_absolute=fit.get('moment_absolute'),nfev=fit.get('nfev'))
            if fit['success']:
                result.update(nodes=fit['nodes'],weights=fit['weights'])
        return result
    rng=np.random.default_rng(20261090+i)
    trials=[]
    for j in range(24):
        sigma=(.03,.1,.3,1.)[j//6]
        z0=rng.normal(0,sigma,size=len(base))
        started=time.perf_counter()
        before=evaluate(z0)
        fit=minimize(loss,z0,jac=True,method='L-BFGS-B',
                     options=dict(maxiter=600,ftol=1e-15,gtol=1e-12,maxls=30))
        after=evaluate(fit.x)
        trials.append(dict(index=j,sigma=sigma,optimizer_nfev=int(fit.nfev),
                           seconds=time.perf_counter()-started,before=before,after=after))
        print(json.dumps(dict(index=i,start=j,before=before['success'],after=after['success'])),flush=True)
    result=dict(index=i,R=len(weights),r=k,order=t,seed=20261090+i,trials=trials)
    save(f'{family}_directed_{i:02d}.json',result)
    print(json.dumps(dict(index=i,before=sum(x['before']['success'] for x in trials),
                          after=sum(x['after']['success'] for x in trials),
                          converted=sum(x['after']['success'] and not x['before']['success'] for x in trials))),flush=True)

if __name__=='__main__':
    i=int(sys.argv[2])
    family=sys.argv[3] if len(sys.argv)>3 else 'quartic_rank5'
    if sys.argv[1]=='nodes': nodes_control(i,family)
    else: directed(i,family)
