# -*- coding: utf-8 -*-
"""
Fly-scan support: continuous trajectories for frames recorded while the
sample moves.

A fly-scan diffraction pattern is the incoherent time average of the patterns
along the path travelled during the exposure. Frame ``j`` (start time ``t_j``,
exposure ``T``) is modelled with ``K`` nodes at the midpoint-rule times
``t_jk = t_j + T*(k - 0.5)/K``, placed at ``s_jk = r(t_jk)`` on a trajectory
``r(t)``. The trajectory is a uniform B-spline in time (cubic or linear), so the node
positions are linear in the control points, ``s = B c``, with ``B`` sparse.

The scan models :py:class:`ptypy.core.manager.FlyScanFull` and
:py:class:`ptypy.core.manager.BlockFlyScanFull` and the trajectory refinement
(:py:mod:`ptypy.engines.trajectory`) build on this module.

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ['Trajectory', 'TrajectorySolver', 'node_times', 'nodes_per_frame',
           'estimate_probe_resolution', 'estimate_resolution_from_diffraction',
           'probe_gradient', 'object_gradient', 'second_difference_matrix',
           'intensity_jacobian', 'loss_weights', 'node_terms']


def _bspline_weights(u):
    """Uniform cubic B-spline weights b0..b3 for local parameter u, shape (4, N)."""
    u2 = u * u
    u3 = u2 * u
    return np.array([(1 - u) ** 3 / 6.,
                     (3 * u3 - 6 * u2 + 4) / 6.,
                     (-3 * u3 + 3 * u2 + 3 * u + 1) / 6.,
                     u3 / 6.])


def _bspline_dweights(u):
    """Derivatives db/du of the uniform cubic B-spline weights, shape (4, N)."""
    u2 = u * u
    return np.array([-(1 - u) ** 2 / 2.,
                     1.5 * u2 - 2 * u,
                     -1.5 * u2 + u + 0.5,
                     u2 / 2.])


def _linear_weights(u):
    """Weights of the two neighbouring control points of a linear spline, shape (2, N)."""
    return np.array([1 - u, u])


def _linear_dweights(u):
    return np.array([-np.ones_like(u), np.ones_like(u)])


# weights, their derivatives, and the offset of the first control point of a segment
_SPLINES = {3: (_bspline_weights, _bspline_dweights, 1),
            1: (_linear_weights, _linear_dweights, 0)}


def second_difference_matrix(M):
    """Second-difference operator D2 of shape (M-2, M) as a sparse matrix."""
    if M < 3:
        return sp.csr_matrix((0, M))
    return sp.diags([np.ones(M - 2), -2 * np.ones(M - 2), np.ones(M - 2)],
                    [0, 1, 2], shape=(M - 2, M), format='csr')


class Trajectory(object):
    """
    Uniform B-spline ``r(t)`` with control points ``c`` of shape (M, 2),
    cubic (``order`` 3) or linear (``order`` 1).

    Knot ``m`` sits at ``tau_m = t0 + m*dtau``. For ``t`` in segment
    ``[tau_i, tau_{i+1})`` the cubic curve is
    ``r(t) = sum_l b_l(u) c_{i-1+l}``, ``u = (t - tau_i)/dtau``.
    Valid segments are ``i = 1 .. M-3``. Times outside are evaluated by
    extending the first or last segment polynomial.

    The cubic curve does not pass through the control points. Use
    :py:meth:`fit` to obtain control points from sampled positions.

    The linear curve is ``r(t) = (1-u) c_i + u c_{i+1}`` with segments
    ``i = 0 .. M-2``. It passes through the control points, which are the
    positions at the knots, and its velocity jumps there.
    """

    def __init__(self, t0, dtau, control_points, order=3):
        self.t0 = float(t0)
        self.dtau = float(dtau)
        self.control_points = np.array(control_points, dtype=np.float64)
        if order not in _SPLINES:
            raise ValueError('Spline order must be 1 or 3, got %s' % str(order))
        self.order = int(order)
        if self.control_points.ndim != 2 or self.control_points.shape[0] < self.order + 1:
            raise ValueError('Need control points of shape (M>=%d, D), got %s'
                             % (self.order + 1, str(self.control_points.shape)))
        if self.dtau <= 0:
            raise ValueError('Knot spacing dtau must be positive')

    @property
    def M(self):
        return self.control_points.shape[0]

    @property
    def t_range(self):
        """Time interval covered by the valid segments."""
        first = _SPLINES[self.order][2]
        return self.t0 + first * self.dtau, self.t0 + (self.M - 1 - first) * self.dtau

    def _segment(self, times):
        x = (np.asarray(times, dtype=np.float64) - self.t0) / self.dtau
        first = _SPLINES[self.order][2]
        i = np.clip(np.floor(x).astype(int), first, self.M - 2 - first)
        return i, x - i

    def _matrix(self, times, derivative=False):
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        i, u = self._segment(times)
        w = _SPLINES[self.order][1 if derivative else 0](u)
        N, n = len(times), len(w)
        rows = np.repeat(np.arange(N), n)
        cols = (i[:, None] - _SPLINES[self.order][2] + np.arange(n)[None, :]).ravel()
        return sp.csr_matrix((w.T.ravel(), (rows, cols)), shape=(N, self.M))

    def basis(self, times):
        """Sparse basis matrix B (len(times), M) with r(times) = B @ c."""
        return self._matrix(times)

    def dbasis(self, times):
        """Sparse matrix of the time derivative, r'(times) = dB @ c."""
        return self._matrix(times, derivative=True) / self.dtau

    def __call__(self, times):
        return self.basis(times) @ self.control_points

    def velocity(self, times):
        return self.dbasis(times) @ self.control_points

    def second_difference_matrix(self):
        return second_difference_matrix(self.M)

    @classmethod
    def fit(cls, times, positions, dtau, lam_smooth=0.0, order=3):
        """
        Least-squares (P-spline) fit of a trajectory to sampled positions.

        Minimises ``||B c - s||^2 + lam_smooth*||D2 c||^2``. For the cubic
        spline one phantom control point is padded at each end so the curve
        covers all times.
        A vanishing smoothness term is always added so control points that
        no sample constrains stay well defined.

        Parameters
        ----------
        times : array (N,)
        positions : array (N, D)
        dtau : float
            Knot spacing [same unit as times].
        lam_smooth : float
            Weight of the second-difference penalty.
        order : int
            Spline order, 3 (cubic) or 1 (linear).
        """
        times = np.asarray(times, dtype=np.float64)
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim == 1:
            positions = positions[:, None]
        tmin, tmax = times.min(), times.max()
        nseg = max(int(np.ceil((tmax - tmin) / dtau - 1e-9)), 1)
        first = _SPLINES[order][2]
        M = nseg + 1 + 2 * first
        t0 = tmin - first * dtau
        traj = cls(t0, dtau, np.zeros((M, positions.shape[1])), order)
        B = traj.basis(times)
        D2 = traj.second_difference_matrix()
        BtB = (B.T @ B).tocsc()
        DtD = (D2.T @ D2).tocsc()
        scale = BtB.diagonal().mean() if BtB.nnz else 1.0
        A = BtB + (lam_smooth + 1e-9 * scale) * DtD + 1e-12 * scale * sp.identity(M, format='csc')
        traj.control_points = np.asarray(spla.spsolve(A, B.T @ positions)).reshape(M, -1)
        return traj

    def copy(self):
        return Trajectory(self.t0, self.dtau, self.control_points.copy(), self.order)

    def to_dict(self):
        return {'t0': self.t0, 'dtau': self.dtau, 'order': self.order,
                'control_points': self.control_points.copy()}

    @classmethod
    def from_dict(cls, dct):
        return cls(dct['t0'], dct['dtau'], dct['control_points'], dct.get('order', 3))

    def _to_dict(self):
        # ptypy's io layer serialises objects through _to_dict/_from_dict
        return self.to_dict()

    @classmethod
    def _from_dict(cls, dct):
        return cls.from_dict(dct)


def node_times(frame_times, exposure, K_per_frame):
    """
    Midpoint-rule node times of each frame.

    Returns
    -------
    times : (N_nodes,) array
    frame_index : (N_nodes,) int array, position of the frame in ``frame_times``
    node_index : (N_nodes,) int array, k = 0 .. K_j-1
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    K = np.broadcast_to(np.asarray(K_per_frame, dtype=int), frame_times.shape)
    frame_index = np.repeat(np.arange(len(frame_times)), K)
    starts = np.concatenate([[0], np.cumsum(K)[:-1]])
    node_index = np.arange(K.sum()) - np.repeat(starts, K)
    alpha = (node_index + 0.5) / K[frame_index]
    exposure = np.broadcast_to(np.asarray(exposure, dtype=np.float64), frame_times.shape)
    times = frame_times[frame_index] + exposure[frame_index] * alpha
    return times, frame_index, node_index


def nodes_per_frame(traj, frame_times, exposure, delta, max_nodes=9, nsub=16):
    """
    Number of nodes per frame from the motion and the probe resolution.

    The intensity as a function of the probe shift is band-limited to
    ``1/delta`` (``delta = lambda/(2 NA)``), so neighbouring nodes must be at
    most ``delta/2`` apart. Nodes sit at the midpoints of ``K`` equal time
    slices of the exposure (equal weights), so each node stands for the path
    travelled during its slice. ``K_j`` is the smallest ``K`` for which no slice
    covers more than ``delta/2`` of path. With constant speed this is
    ``ceil(2 L_j / delta)`` (``L_j`` the path length of the frame). If the stage
    accelerates during the exposure, for example at a turnaround, the fastest
    slice sets ``K_j``, so the gap condition holds there too.

    Path lengths are integrated from the trajectory speed with ``nsub`` points
    per slice. The result is clamped to ``[1, max_nodes]``.
    """
    frame_times = np.asarray(frame_times, dtype=np.float64)
    exposure = np.broadcast_to(np.asarray(exposure, dtype=np.float64), frame_times.shape)
    K = np.ones(len(frame_times), dtype=int)
    todo = np.arange(len(frame_times))
    u = (np.arange(nsub) + 0.5) / nsub          # midpoint rule inside each slice
    for k in range(1, max_nodes + 1):
        if not len(todo):
            break
        # slice m of frame j covers [t_j + T m/k, t_j + T (m+1)/k]
        a = (np.arange(k)[:, None] + u[None, :]) / k                     # (k, nsub)
        t = frame_times[todo, None, None] + exposure[todo, None, None] * a[None]
        speed = np.sqrt((traj.velocity(t.ravel()) ** 2).sum(-1)).reshape(t.shape)
        longest = (speed.mean(-1) * exposure[todo, None] / k).max(-1)   # path of the longest slice
        ok = longest <= delta / 2 * (1 + 1e-9)
        K[todo[ok]] = k
        K[todo[~ok]] = k + 1
        todo = todo[~ok]
    return np.clip(K, 1, max_nodes)


def _radius_enclosing(power, q, fraction):
    order = np.argsort(q.ravel())
    cum = np.cumsum(power.ravel()[order])
    if cum[-1] <= 0:
        raise ValueError('Cannot estimate a radius from zero power')
    return q.ravel()[order][np.searchsorted(cum, fraction * cum[-1])]


def estimate_probe_resolution(probe, psize, fraction=0.9):
    """
    Probe resolution ``delta = lambda/(2 NA)`` from the pupil extent of the probe.

    The pupil radius ``NA/lambda`` is taken as the spatial frequency radius
    enclosing ``fraction`` of the power of ``F{P}`` (summed over modes).

    Parameters
    ----------
    probe : array (..., ny, nx)
    psize : float or (2,) real-space pixel size [m]
    """
    probe = np.asarray(probe)
    psize = np.broadcast_to(np.asarray(psize, dtype=np.float64), (2,))
    sh = probe.shape[-2:]
    power = np.abs(np.fft.fft2(probe)) ** 2
    power = power.reshape((-1,) + sh).sum(0)
    q0 = np.fft.fftfreq(sh[0], psize[0])
    q1 = np.fft.fftfreq(sh[1], psize[1])
    q = np.sqrt(q0[:, None] ** 2 + q1[None, :] ** 2)
    return 1. / (2. * _radius_enclosing(power, q, fraction))


def estimate_resolution_from_diffraction(mean_frame, resolution, fraction=0.9, mask=None):
    """
    Probe resolution estimate from the mean far-field diffraction pattern.

    For a focused probe the bright-field disc of the mean pattern has radius
    ``NA/lambda``. The radius enclosing ``fraction`` of the mean power around
    the frame centre is used.

    Parameters
    ----------
    mean_frame : (ny, nx) array, centred (ptypy convention)
    resolution : float or (2,) real-space pixel size [m]
    """
    mean_frame = np.asarray(mean_frame, dtype=np.float64)
    if mask is not None:
        mean_frame = mean_frame * mask
    res = np.broadcast_to(np.asarray(resolution, dtype=np.float64), (2,))
    sh = mean_frame.shape
    q0 = (np.arange(sh[0]) - sh[0] // 2) / (sh[0] * res[0])
    q1 = (np.arange(sh[1]) - sh[1] // 2) / (sh[1] * res[1])
    q = np.sqrt(q0[:, None] ** 2 + q1[None, :] ** 2)
    return 1. / (2. * _radius_enclosing(mean_frame, q, fraction))


def _spectral_gradient(a, psize):
    a = np.asarray(a)
    psize = np.broadcast_to(np.asarray(psize, dtype=np.float64), (2,))
    sh = a.shape[-2:]
    q0 = np.fft.fftfreq(sh[0], psize[0])[:, None]
    q1 = np.fft.fftfreq(sh[1], psize[1])[None, :]
    fa = np.fft.fft2(a)
    out = np.array([np.fft.ifft2(2j * np.pi * q0 * fa), np.fft.ifft2(2j * np.pi * q1 * fa)])
    return out.astype(a.dtype if np.iscomplexobj(a) else np.complex128)


def lowpass_object(obj, sigma, xp=np):
    """
    Gaussian blur (``sigma`` in pixels) of an object array along its last two
    axes, by multiplication in Fourier space. ``xp`` is numpy or cupy.

    A position gradient taken on a blurred object is valid over a distance of
    the order of ``sigma`` instead of a fraction of the probe resolution.
    """
    if not sigma or sigma <= 0:
        return obj
    q0 = xp.fft.fftfreq(obj.shape[-2])[:, None]
    q1 = xp.fft.fftfreq(obj.shape[-1])[None, :]
    filt = xp.exp(-2 * np.pi ** 2 * sigma ** 2 * (q0 ** 2 + q1 ** 2))
    return xp.fft.ifft2(xp.fft.fft2(obj) * filt).astype(obj.dtype)


def lowpass_sigma(iteration, start, lowpass, interval, delta, psize):
    """
    Blur in pixels at an iteration: ``lowpass * delta`` at ``start``, halved
    every ``interval`` iterations, zero once it is below half a pixel.
    """
    if not lowpass or lowpass <= 0:
        return 0.
    sigma = lowpass * delta / float(np.max(psize)) * 0.5 ** ((iteration - start) // max(int(interval), 1))
    return float(sigma) if sigma >= 0.5 else 0.


def object_gradient(obj, psize, method='fourier'):
    """
    Spatial gradient of an object array along its last two axes,
    ``out[a] = dO/dr_a`` in the order of view coordinates.

    The derivative of the exit wave of a node with respect to its object-view
    coordinate ``c`` is ``d psi/dc_a = P * dO/dr_a`` (``psi = P(r) O(r + c)``).
    Taken on the whole object storage it does not depend on the probe
    vanishing at the edge of its window.

    Parameters
    ----------
    obj : array (..., ny, nx)
    psize : float or (2,) pixel size [m]
    method : 'central' or 'fourier'
        Central differences are local, so the sharp edges of a reconstructed
        object (e.g. at the border of the scanned area) do not ring across the
        whole object. They are the derivative of ptypy's integer-pixel model
        for one-pixel moves. 'fourier' is exact for band-limited objects.

    Returns
    -------
    array (2, ..., ny, nx), complex
    """
    obj = np.asarray(obj)
    if method == 'fourier':
        return _spectral_gradient(obj, psize)
    psize = np.broadcast_to(np.asarray(psize, dtype=np.float64), (2,))
    out = np.zeros((2,) + obj.shape, dtype=obj.dtype if np.iscomplexobj(obj) else np.complex128)
    out[0][..., 1:-1, :] = (obj[..., 2:, :] - obj[..., :-2, :]) / (2 * psize[0])
    out[1][..., :, 1:-1] = (obj[..., :, 2:] - obj[..., :, :-2]) / (2 * psize[1])
    return out


def probe_gradient(probe, psize, grids=None, lz=None):
    """
    Spatial gradient of the probe by FFT, along the two view axes.

    Alternative route to the position derivative for far-field geometries:
    ``P grad(O) = grad(P O) - grad(P) O`` and the first term does not change
    the far-field intensity, so ``d|Psi|^2/dc = 2 Re[conj(Psi) * (-fw(grad(P) O))]``.
    This only holds if the probe vanishes at the edge of its window (the
    spectral derivative wraps around otherwise), which is why the engines use
    :py:func:`object_gradient` instead.

    If ``grids`` (the sample-plane grids of a far-field propagator,
    ``propagator.grids_sam``) and ``lz = lambda*z`` are given, the gradient of
    the quadratic pre-propagation phase is included, i.e. the result is
    ``exp(-i pi r^2/lz) * grad(exp(i pi r^2/lz) P)``.

    Returns
    -------
    array (2, ..., ny, nx), complex
    """
    probe = np.asarray(probe)
    out = _spectral_gradient(probe, psize)
    if grids is not None and lz is not None:
        out[0] = out[0] + 2j * np.pi * np.asarray(grids[0]) / lz * probe
        out[1] = out[1] + 2j * np.pi * np.asarray(grids[1]) / lz * probe
    return out


def intensity_jacobian(psi, dpsi):
    """
    Derivative of ``|Psi|^2`` with respect to the node's object-view coordinate,

    ``J_a = 2 Re[conj(Psi) * dPsi_a]``

    with ``psi = fw(P*O)`` and ``dpsi[a] = fw(P * dO/dr_a)`` (see
    :py:func:`object_gradient`).

    Parameters
    ----------
    psi : (..., ny, nx) complex
    dpsi : (2, ..., ny, nx) complex

    Returns
    -------
    (2, ..., ny, nx) real
    """
    return 2. * (psi.conj()[None] * dpsi).real


def loss_weights(ML_type, Imodel, I, w, fic=1.0, eps=1e-6):
    """
    Per-pixel weights turning ``J`` into node gradients and curvatures.

    For a node, ``g = sum_q R*J`` and ``H = sum_q C*J J^T``, where ``Imodel`` is
    the unscaled model intensity of the whole frame (sum over all its PODs) and
    ``fic`` the floating-intensity coefficient. The conventions follow the
    noise models of the ML engine:

    - gaussian, ``LL = sum w (fic*Imodel - I)^2``:
      ``R = 2 w (fic*Imodel - I) fic``, ``C = 2 w fic^2``
    - poisson, ``LL = sum w (Im - I ln Im)``, ``Im = fic*Imodel + eps``:
      ``R = w (1 - I/Im) fic``, ``C = w (I/Im^2) fic^2``

    ``w`` is the gaussian weight array or, for poisson, the mask.
    """
    if ML_type == 'gaussian':
        return 2. * w * (fic * Imodel - I) * fic, 2. * w * fic ** 2
    elif ML_type == 'poisson':
        Im = fic * Imodel + eps
        return w * (1. - I / Im) * fic, w * (I / Im ** 2) * fic ** 2
    raise NotImplementedError('Trajectory refinement is not available for ML_type %s. '
                              'The euclid model sums amplitudes over PODs, which does '
                              'not describe an incoherent sum of nodes.' % ML_type)


def node_terms(J, R, C):
    """
    Node gradient (2,) and Gauss-Newton curvature (2, 2) from ``J`` (2, ny, nx)
    and the weights of :py:func:`loss_weights`.
    """
    g = (R[None] * J).reshape(2, -1).sum(1)
    CJ = (C[None] * J).reshape(2, -1)
    Jf = J.reshape(2, -1)
    return g, CJ @ Jf.T


class TrajectorySolver(object):
    """
    Gauss-Newton step for the trajectory control points.

    With node gradients ``g`` (N, 2), node Gauss-Newton curvatures ``H``
    (N, 2, 2) and the basis ``B`` (N, M):

    ``g_c = B^T g``, ``H_c = B^T blockdiag(H) B`` and

    ``dc = -(H_c + s*(smoothness*D2^T D2 + (prior + damping)*I))^-1 (g_c + s*prior*(c - c0))``

    where ``s`` is the mean diagonal of ``H_c``, which makes the
    regularisation weights dimensionless. The smoothness term regularises the
    step, not the trajectory itself, so sharp turnarounds are not biased.
    The global translation of the step is removed (unless ``prior > 0``,
    translating all positions is equivalent to translating the object), and
    the step is scaled down uniformly so no control point moves further
    than ``max_step``.
    """

    def __init__(self, B, c0, smoothness=0.0, prior=0.0, damping=1e-3,
                 max_step=None, remove_translation=True):
        self.B = sp.csr_matrix(B)
        self.c0 = np.array(c0, dtype=np.float64)
        self.M = self.c0.shape[0]
        self.D = self.c0.shape[1]
        self.smoothness = smoothness
        self.prior = prior
        self.damping = damping
        self.max_step = max_step
        self.remove_translation = remove_translation
        D2 = second_difference_matrix(self.M)
        self._DtD = sp.kron((D2.T @ D2), sp.identity(self.D), format='csc')
        self._B2 = sp.kron(self.B, sp.identity(self.D), format='csr')

    def assemble(self, g_nodes, H_nodes):
        """Return g_c (M*D,) and H_c (M*D, M*D) sparse."""
        N, D = self.B.shape[0], self.D
        g_nodes = np.asarray(g_nodes, dtype=np.float64).reshape(N, D)
        H_nodes = np.asarray(H_nodes, dtype=np.float64).reshape(N, D, D)
        g_c = (self.B.T @ g_nodes).ravel()
        base = (np.arange(N) * D)[:, None, None]
        rows = np.broadcast_to(base + np.arange(D)[None, :, None], (N, D, D)).ravel()
        cols = np.broadcast_to(base + np.arange(D)[None, None, :], (N, D, D)).ravel()
        Hbd = sp.csr_matrix((H_nodes.ravel(), (rows, cols)), shape=(N * D, N * D))
        H_c = (self._B2.T @ Hbd @ self._B2).tocsc()
        return g_c, H_c

    def step(self, c, g_nodes, H_nodes):
        """Gauss-Newton step dc (M, D) and a dict with diagnostics."""
        c = np.asarray(c, dtype=np.float64)
        g_c, H_c = self.assemble(g_nodes, H_nodes)
        diag = H_c.diagonal()
        observed = diag > 0
        info = {'gnorm': float(np.linalg.norm(g_c)), 'scaled': 1.0}
        if not observed.any():
            return np.zeros_like(c), info
        s = diag[observed].mean()
        n = self.M * self.D
        A = H_c + s * (self.smoothness * self._DtD
                       + (self.prior + self.damping) * sp.identity(n, format='csc'))
        rhs = g_c + s * self.prior * (c - self.c0).ravel()
        dc = -np.asarray(spla.spsolve(A.tocsc(), rhs)).reshape(self.M, self.D)
        info['predicted_decrease'] = float(-(rhs @ dc.ravel()) - 0.5 * dc.ravel() @ (H_c @ dc.ravel()))
        if self.remove_translation and self.prior <= 0:
            obs_cp = observed.reshape(self.M, self.D).any(1)
            dc -= dc[obs_cp].mean(0)
        if self.max_step is not None:
            m = np.sqrt((dc ** 2).sum(1)).max()
            if m > self.max_step:
                dc *= self.max_step / m
                info['scaled'] = self.max_step / m
        return dc, info

    def backtrack(self, c, dc, loss_fn, loss0=None, max_halvings=3, max_doublings=0):
        """
        Halve ``dc`` while ``loss_fn(c + dc)`` does not decrease, at most
        ``max_halvings`` times. Returns the accepted step (zero if none) and
        the corresponding loss.

        With ``max_doublings > 0`` the step is first doubled, up to that many
        times, while the loss does not increase and no control point moves
        further than ``max_step``, and the best of these is taken. Far from the
        solution the Gauss-Newton step has the right direction but is much too
        short, because the linearisation of the object only holds over a
        fraction of the probe resolution. A step that is too short to move any
        integer-pixel view leaves the loss unchanged, which is why growing is
        tried before halving.
        """
        if loss0 is None:
            loss0 = loss_fn(c)
        best, best_loss = None, loss0
        m = np.sqrt((dc ** 2).sum(1)).max()
        f = 1.
        for k in range(max_doublings + 1):
            loss = loss_fn(c + f * dc)
            if loss < best_loss:
                best, best_loss = f * dc, loss
            elif loss > best_loss:
                break
            if self.max_step is None or m <= 0 or f * m >= 0.99 * self.max_step:
                break
            f = min(2. * f, self.max_step / m)
        if best is not None:
            return best, best_loss
        step = 0.5 * dc
        for _ in range(max_halvings):
            loss = loss_fn(c + step)
            if loss < loss0:
                return step, loss
            step *= 0.5
        return np.zeros_like(dc), loss0
