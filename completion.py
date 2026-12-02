"""Experimental bivariate Hankel completion; independent of the old solver.

Unknown moments are free variables, not independently assigned matrix entries.
No positive-semidefinite constraint: signed/complex weights are allowed.
Low rank alone is never accepted as a Waring decomposition.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial
import numpy as np
from scipy.linalg import qr


def indices(degree):
    return tuple((j, total-j) for total in range(degree+1)
                 for j in range(total, -1, -1))


def moments(nodes, weights, degree):
    nodes = np.asarray(nodes)
    weights = np.asarray(weights)
    return np.asarray([np.sum(weights * nodes[:, 0]**j * nodes[:, 1]**k)
                       for j, k in indices(degree)], dtype=complex)


def relative_error(actual, expected):
    return float(np.linalg.norm(actual-expected) /
                 max(np.linalg.norm(expected), np.finfo(float).eps))


def polynomial_error(nodes, weights, target, degree):
    reconstructed = moments(nodes, weights, degree)
    multipliers = np.asarray([factorial(degree) /
        (factorial(degree-j-k)*factorial(j)*factorial(k))
        for j, k in indices(degree)])
    return relative_error(multipliers*reconstructed, multipliers*target)


def catalecticant_diagnostics(target, degree, rtol=1e-10):
    lookup = dict(zip(indices(degree), target))
    records = []
    for p in range(degree+1):
        matrix = np.asarray([[lookup[(a[0]+b[0], a[1]+b[1])]
            for b in indices(degree-p)] for a in indices(p)])
        singular = np.linalg.svd(matrix, compute_uv=False)
        tolerance = rtol*singular[0]
        records.append(dict(p=p, singular_values=singular.tolist(),
                            tolerance=float(tolerance),
                            rank=int(np.count_nonzero(singular>tolerance))))
    return max(row['rank'] for row in records), records


@dataclass
class HankelLayout:
    degree: int
    order: int

    def __post_init__(self):
        if 2*self.order < self.degree:
            raise ValueError('extension must include every input coefficient')
        self.basis = indices(self.order)
        self.extended = indices(2*self.order)
        self.lookup = {a: i for i, a in enumerate(self.extended)}
        self.entry = np.asarray([[self.lookup[(a[0]+b[0], a[1]+b[1])]
            for b in self.basis] for a in self.basis])
        self.counts = np.bincount(self.entry.ravel(), minlength=len(self.extended))
        self.known_count = len(indices(self.degree))
        self.interior_count = len(indices(self.order-1))

    def matrix(self, h):
        return h[self.entry]

    def project_hankel(self, matrix, target):
        """Frobenius orthogonal projection, with observed moments fixed exactly."""
        flat = self.entry.ravel()
        h = (np.bincount(flat, weights=matrix.real.ravel(), minlength=len(self.extended))
             + 1j*np.bincount(flat, weights=matrix.imag.ravel(), minlength=len(self.extended)))
        h /= self.counts
        h[:self.known_count] = target
        return h


def recover(layout, h, rank, target, tolerance=1e-8, real_nodes=True):
    """Flatness, commuting/simple joint spectrum, and independent validation."""
    H = layout.matrix(h)
    n0 = layout.interior_count
    H0 = H[:n0, :n0]
    s = np.linalg.svd(H, compute_uv=False)
    s0 = np.linalg.svd(H0, compute_uv=False)
    threshold = max(1e-10*s[0], 10*np.finfo(float).eps*s[0])
    threshold0 = max(1e-10*s0[0], 10*np.finfo(float).eps*s0[0])
    record = dict(success=False, reason='', extended_singular_values=s.tolist(),
        interior_singular_values=s0.tolist(), rank_tolerance=float(threshold),
        interior_rank_tolerance=float(threshold0),
        extended_rank=int(np.sum(s>threshold)), interior_rank=int(np.sum(s0>threshold0)))
    if rank > n0 or s0[rank-1] <= threshold0:
        record['reason'] = 'interior_rank_below_target'
        return record
    # Use a rank-revealing column basis. A nonsingular principal block is
    # expected for a genuine rank-r symmetric moment factorization.
    _, _, pivots = qr(H0, pivoting=True, mode='economic')
    selected = pivots[:rank]
    basis = [layout.basis[i] for i in selected]
    block = H0[np.ix_(selected, selected)]
    record['basis'] = basis
    record['basis_condition'] = float(np.linalg.cond(block))
    if not np.isfinite(record['basis_condition']) or record['basis_condition'] > 1e12:
        record['reason'] = 'ill_conditioned_basis'
        return record
    shifted = []
    for shift in ((1, 0), (0, 1)):
        shifted.append(np.asarray([[h[layout.lookup[(a[0]+b[0]+shift[0],
                          a[1]+b[1]+shift[1])]] for b in basis] for a in basis]))
    My, Mz = [np.linalg.solve(block, matrix) for matrix in shifted]
    comm = np.linalg.norm(My@Mz-Mz@My)/max(1., np.linalg.norm(My)*np.linalg.norm(Mz))
    record['commutator_relative'] = float(comm)
    best = None
    for mix in (np.sqrt(2), -np.sqrt(3), 0.317):
        _, eigenvectors = np.linalg.eig(My+mix*Mz)
        if np.linalg.cond(eigenvectors) > 1e12:
            continue
        Y = np.linalg.solve(eigenvectors, My@eigenvectors)
        Z = np.linalg.solve(eigenvectors, Mz@eigenvectors)
        off = (np.linalg.norm(Y-np.diag(np.diag(Y)))+
               np.linalg.norm(Z-np.diag(np.diag(Z))))/max(1.,np.linalg.norm(Y)+np.linalg.norm(Z))
        if best is None or off < best[0]:
            best = off, np.column_stack((np.diag(Y), np.diag(Z)))
    if best is None:
        record['reason'] = 'no_stable_joint_eigenbasis'
        return record
    off, nodes = best
    record['joint_diagonalization_error'] = float(off)
    record['node_imag_max'] = float(np.max(np.abs(nodes.imag)))
    if real_nodes:
        if record['node_imag_max'] > 1e-7:
            record['reason'] = 'nonreal_nodes'
            return record
        nodes = nodes.real.astype(complex)
    A = np.asarray([nodes[:, 0]**j*nodes[:, 1]**k for j, k in indices(layout.degree)])
    weights, _, weight_rank, weight_singular = np.linalg.lstsq(A, target, rcond=1e-12)
    record['weight_rank'] = int(weight_rank)
    record['weight_singular_values'] = weight_singular.tolist()
    record['weight_rcond'] = 1e-12
    record['moment_relative_error'] = relative_error(A@weights, target)
    record['moment_absolute_error'] = float(np.linalg.norm(A@weights-target))
    record['polynomial_relative_error'] = polynomial_error(nodes, weights, target, layout.degree)
    record['completion_relative_error'] = relative_error(moments(nodes, weights, 2*layout.order), h)
    record['nodes'] = nodes
    record['weights'] = weights
    record['effective_terms'] = int(np.sum(np.abs(weights) > 1e-10*max(1.,np.max(np.abs(weights)))))
    record['decomposition_verified'] = bool(
        record['moment_relative_error'] <= tolerance and
        record['polynomial_relative_error'] <= tolerance)
    # The original coefficient check is decisive for a valid decomposition;
    # consistency with the completed matrix is separately required here.
    valid = (record['moment_relative_error'] <= tolerance and
             record['polynomial_relative_error'] <= tolerance and
             record['completion_relative_error'] <= 1e-6 and
             comm <= 1e-6 and off <= 1e-6)
    record['success'] = bool(valid)
    record['reason'] = 'verified' if valid else 'reconstruction_or_structure_failed'
    return record


def alternating_completion(layout, target, rank, initial_h, *, max_iterations=3000,
                           tail_tolerance=1e-11, check_every=50):
    h = np.asarray(initial_h, dtype=complex).copy()
    h[:layout.known_count] = target
    history = []
    diagnostics = None
    for iteration in range(max_iterations+1):
        H = layout.matrix(h)
        U, singular, Vh = np.linalg.svd(H, full_matrices=False)
        tail = float(np.linalg.norm(singular[rank:])/max(np.linalg.norm(singular), 1e-300))
        if iteration % check_every == 0 or iteration == max_iterations or tail <= tail_tolerance:
            history.append(dict(iteration=iteration, relative_rank_tail=tail))
            if tail <= 1e-7 or iteration == max_iterations:
                try:
                    diagnostics = recover(layout, h, rank, target)
                except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                    diagnostics = dict(success=False, reason=type(error).__name__+': '+str(error))
                if diagnostics['success']:
                    break
        if iteration == max_iterations:
            break
        low_rank = (U[:, :rank]*singular[:rank])@Vh[:rank, :]
        h = layout.project_hankel(low_rank, target)
        if not np.all(np.isfinite(h)):
            diagnostics = dict(success=False, reason='nonfinite_completion')
            break
    return dict(success=bool(diagnostics and diagnostics['success']),
                iterations=iteration, relative_rank_tail=tail,
                known_max_error=float(np.max(np.abs(h[:layout.known_count]-target))),
                history=history, recovery=diagnostics, completed_moments=h)
