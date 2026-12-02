"""Completion proposes nodes; original fixed-support VP refines observed data.

This module never changes the frozen original solver. Every candidate is
independently checked with its full, unthresholded weights before acceptance.
"""
import numpy as np
from completion import (HankelLayout, indices, moments, polynomial_error,
                        relative_error, recover)
from ternary_waring.double_vandermonde_sparse.variable_projection import update_bc_variable_projection


def verify(degree, target, nodes, weights, tolerance=1e-8):
    nodes=np.asarray(nodes)
    weights=np.asarray(weights)
    if (nodes.ndim != 2 or nodes.shape[1] != 2 or len(weights)!=len(nodes)
            or not np.all(np.isfinite(nodes)) or not np.all(np.isfinite(weights))):
        return dict(success=False,reason='nonfinite_or_malformed')
    if np.max(np.abs(nodes.imag))>1e-7:
        return dict(success=False,reason='nonreal_nodes')
    fitted=moments(nodes,weights,degree)
    absolute=float(np.linalg.norm(fitted-target))
    relative=relative_error(fitted,target)
    poly=polynomial_error(nodes,weights,target,degree)
    return dict(success=bool(absolute<=tolerance and poly<=tolerance),
        moment_absolute=absolute,moment_relative=relative,polynomial_relative=poly,
        terms=len(weights),reason='verified' if absolute<=tolerance and poly<=tolerance else 'residual_failed')


def refine(degree, target, candidate_nodes, max_nfev=1000):
    nodes=np.asarray(candidate_nodes,dtype=complex)
    if not np.all(np.isfinite(nodes)) or np.max(np.abs(nodes.imag))>1e-7:
        return dict(success=False,reason='invalid_node_candidate')
    nodes=nodes.real
    k=len(nodes)
    fit=update_bc_variable_projection(degree,nodes[:,0],nodes[:,1],
        tuple((i,i) for i in range(k)),np.real_if_close(target),
        max_nfev=max_nfev,optimizer_gtol=1e-12)
    result_nodes=np.column_stack((fit.b,fit.c))
    weights=np.diag(fit.Gamma)
    result=verify(degree,target,result_nodes,weights)
    result.update(nodes=result_nodes,weights=weights,nfev=fit.nfev,
                  optimizer_success=fit.success,initial_projected_residual=fit.initial_residual_norm)
    return result


def completion_proposals(degree, target, initial_nodes, initial_weights, k,
                         seed=20261014, starts=3, checkpoints=(0,10,50,200,1000)):
    """Yield finite real-node proposals even when flat completion is imperfect."""
    t=max((degree+2)//2,2)
    while len(indices(t-1))<k:
        t+=1
    layout=HankelLayout(degree,t)
    initial=moments(initial_nodes,initial_weights,2*t)
    rng=np.random.default_rng(seed)
    for start in range(starts):
        h=initial.copy()
        if start:
            scale=max(1e-3,float(np.linalg.norm(initial)/np.sqrt(len(initial))))
            perturb=rng.normal(size=len(h))*scale*(.03 if start==1 else .2)
            if np.max(np.abs(target.imag))>0:
                perturb=perturb+1j*rng.normal(size=len(h))*scale*.03
            h=h+perturb
        h[:layout.known_count]=target
        for iteration in range(max(checkpoints)+1):
            H=layout.matrix(h)
            U,s,Vh=np.linalg.svd(H,full_matrices=False)
            if iteration in checkpoints:
                diagnostic=recover(layout,h,k,target)
                yield dict(start=start,iteration=iteration,order=t,
                    rank_tail=float(np.linalg.norm(s[k:])/np.linalg.norm(s)),
                    known_error=float(np.max(np.abs(h[:len(target)]-target))),
                    recovery=diagnostic,completed_moments=h.copy())
            if iteration<max(checkpoints):
                h=layout.project_hankel((U[:,:k]*s[:k])@Vh[:k,:],target)


def attempt_reduction(degree,target,nodes,weights,k,seed=20261014):
    initial_check=verify(degree,target,nodes,weights)
    if not initial_check['success']:
        raise ValueError('Reduction must start with a verified decomposition')
    if k>=len(weights):
        raise ValueError('Reduction target must be strictly smaller')
    attempts=[]
    for proposal in completion_proposals(degree,target,nodes,weights,k,seed):
        diagnostic=proposal['recovery']
        if 'nodes' not in diagnostic:
            attempts.append(dict(proposal=proposal,refinement=None))
            continue
        candidate_nodes=diagnostic['nodes']
        polished=refine(degree,target,candidate_nodes)
        attempts.append(dict(proposal=proposal,refinement=polished))
        if polished['success']:
            return dict(success=True,target=k,nodes=polished['nodes'],weights=polished['weights'],
                        validation=polished,attempts=attempts,
                        source='completion_and_vp',accepted_start=proposal['start'],
                        accepted_iteration=proposal['iteration'])
    return dict(success=False,target=k,nodes=np.asarray(nodes),weights=np.asarray(weights),
                validation=initial_check,attempts=attempts,source='original_preserved')
