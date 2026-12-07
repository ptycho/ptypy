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
:py:class:`ptypy.core.manager.BlockFlyScanFull` build on this module.

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

__all__ = ['Trajectory', 'node_times', 'nodes_per_frame', 'estimate_probe_resolution',
           'estimate_resolution_from_diffraction', 'second_difference_matrix']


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
