# -*- coding: utf-8 -*-
"""
Trajectory refinement for fly-scan models.

The fly-scan models (:py:class:`ptypy.core.manager.FlyScanFull`) describe each
frame as the incoherent sum of nodes placed along a B-spline trajectory. The
engines update object and probe as usual. Every few iterations a Gauss-Newton
step is taken on the trajectory control points, from the position derivatives
of the model intensity (see :py:mod:`ptypy.core.flyscan`).

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import time
from importlib import import_module
import numpy as np

from .. import utils as u
from ..utils.verbose import logger
from ..utils import parallel
from ..core import flyscan

__all__ = ['TrajectoryRefinementMixin', 'TrajectoryRefinement']

# refinement class per backend, looked up in the modules of the engine's base classes
_BACKENDS = [
    ('projectional_serial_stream', None),
    ('projectional_cupy_stream', None),
    ('accelerate.cuda_pycuda', None),
    ('accelerate.ocl_pyopencl', None),
    ('accelerate.cuda_cupy', ('ptypy.accelerate.cuda_cupy.engines.trajectory_cupy', 'TrajectoryRefinementCupy')),
    ('accelerate.base', ('ptypy.accelerate.base.engines.trajectory_serial', 'TrajectoryRefinementSerial')),
]


def _refinement_class(engine):
    modules = [c.__module__ for c in type(engine).__mro__]
    for key, target in _BACKENDS:
        if any(key in m for m in modules):
            if target is None:
                raise NotImplementedError('Trajectory refinement is not available for engine %s' % engine.p.name)
            return getattr(import_module(target[0]), target[1])
    return TrajectoryRefinement


class TrajectoryRefinementMixin(object):
    """
    Adds the position refinement method Trajectory for fly-scan models to an
    engine. The step is taken after the engine's own iterations, so the engine
    itself is not involved.

    Defaults:

    [position_refinement.trajectory]
    default =
    type = Param
    help = Parameters of the method Trajectory
    doc = Gauss-Newton refinement of the B-spline control points of fly-scan models.
       ``start``, ``stop``, ``interval`` and ``record`` of ``position_refinement`` apply.

    [position_refinement.trajectory.steps]
    default = 1
    type = int
    help = Gauss-Newton steps per refinement, with object and probe held fixed
    lowlim = 1

    [position_refinement.trajectory.smoothness]
    default = 0.0
    type = float
    help = Second-difference regularisation of the step
    doc = Relative to the mean curvature of the control points, so dimensionless.
    lowlim = 0

    [position_refinement.trajectory.prior]
    default = 0.0
    type = float
    help = Pull towards the initial trajectory
    doc = Relative to the mean curvature of the control points. With a prior the
       global translation of the step is kept.
    lowlim = 0

    [position_refinement.trajectory.damping]
    default = 0.03
    type = float
    help = Levenberg damping relative to the mean curvature of the control points
    lowlim = 0

    [position_refinement.trajectory.max_step]
    default = None
    type = float, None
    help = Largest control-point move per step [m]
    doc = None means a quarter of the probe resolution.
    lowlim = 0

    [position_refinement.trajectory.object_gradient]
    default = 'fourier'
    type = str
    help = How the object gradient is computed
    choices = ['fourier', 'central']
    doc = 'fourier' (spectral derivative of the object storage) or 'central' (central differences).

    [position_refinement.trajectory.backtrack]
    default = True
    type = bool
    help = Halve the step while the loss does not decrease (at most 3 times)
    doc = Keeps refinement from running away. With integer-pixel views the loss
       changes in jumps, so some sub-pixel steps that are right on average are
       rejected. Switching it off can speed up recovery but risks divergence.

    [position_refinement.trajectory.grow]
    default = 3
    type = int
    help = Largest number of doublings of an accepted step
    doc = Only with backtrack. An accepted step is doubled while the loss keeps
       decreasing and no control point moves further than max_step. Far from
       the solution the Gauss-Newton step is much too short.
    lowlim = 0

    [position_refinement.trajectory.rounding]
    default = True
    type = bool
    help = Account for the integer-pixel rounding of the node views
    doc = The gradient is taken at the pixel-rounded node positions. With this
       switch the step targets the continuous positions, so nodes that are
       already right are left alone instead of being pushed by their rounding
       remainder.

    [position_refinement.trajectory.lowpass]
    default = 0.0
    type = float
    help = Blur of the object for the position gradient, in probe resolutions
    doc = Gaussian sigma at the first refinement step. The gradient is then valid
       over a distance of that order instead of a fraction of the probe
       resolution, which widens the capture range. The blur is halved every
       lowpass_interval iterations and switched off below half a pixel. Only
       the position gradient sees the blurred object.
    lowlim = 0

    [position_refinement.trajectory.lowpass_interval]
    default = 20
    type = int
    help = Iterations after which the blur is halved
    lowlim = 1

    [position_refinement.trajectory.lowpass_loss]
    default = True
    type = bool
    help = Backtrack on the loss of the blurred model
    doc = If False the step is judged on the loss of the sharp model.
    """

    def initialize(self):
        self.trajectory_refinement = None
        super(TrajectoryRefinementMixin, self).initialize()
        pp = self.p.position_refinement
        if pp.method == 'Trajectory' and not (pp.start is None and pp.stop is None):
            self.trajectory_refinement = _refinement_class(self)(self)

    def iterate(self, num=None):
        first = self.curiter
        super(TrajectoryRefinementMixin, self).iterate(num)
        if self.trajectory_refinement is not None:
            self.trajectory_refinement.update(first, self.curiter)

    def finalize(self):
        if self.trajectory_refinement is not None:
            self.trajectory_refinement.finalize()
        super(TrajectoryRefinementMixin, self).finalize()


class TrajectoryRefinement(object):
    """
    Gauss-Newton refinement of the trajectories of all fly-scan models of an
    engine: scheduling, solve, bounds handling, backtracking and recording.

    The node gradients (N, 2) and curvatures (N, 2, 2) come from
    :py:meth:`node_terms`, the loss at the current node positions from
    :py:meth:`loss`, and :py:meth:`apply` moves the nodes. Here they are
    computed per view from the PODs, which works for every numpy engine.
    Subclasses do the same on the data structures of their backend.
    """

    def __init__(self, engine):
        self.engine = engine
        self.schedule = engine.p.position_refinement
        # Merge user values into the defaults (same workaround as position_refinement, issue #256)
        self.p = engine.DEFAULT.position_refinement.trajectory.copy()
        if isinstance(self.schedule.trajectory, dict):
            self.p.update(self.schedule.trajectory)
        self.schedule.trajectory = self.p
        self.noise_model = str(engine.p.get('ML_type', 'gaussian')).lower()
        if self.noise_model not in ('gaussian', 'poisson'):
            raise NotImplementedError('Trajectory refinement is not available for ML_type %s' % self.noise_model)
        self.scans = {}
        for label, scan in engine.ptycho.model.scans.items():
            if getattr(scan, 'fly', None) is None:
                raise RuntimeError('Trajectory refinement needs fly-scan models, scan %s is %s'
                                   % (label, type(scan).__name__))
            if scan.p.propagation != 'farfield':
                raise NotImplementedError('Trajectory refinement needs far-field propagation')
            if np.any(np.asarray(scan.p.resample) != 1):
                raise NotImplementedError('Trajectory refinement does not support resampling')
            max_step = self.p.max_step if self.p.max_step is not None else scan.fly.delta / 4.
            solver = flyscan.TrajectorySolver(scan.fly.B, scan.fly.c0, smoothness=self.p.smoothness,
                                              prior=self.p.prior, damping=self.p.damping, max_step=max_step)
            self.scans[label] = u.Param(scan=scan, solver=solver, history=[], max_step=max_step)
        self.time = 0.
        self._lp_sigma = 0.
        self._lp_cache = {}

    def due(self, it):
        start = self.schedule.start if self.schedule.start is not None else 0
        stop = self.schedule.stop if self.schedule.stop is not None else np.inf
        return start <= it < stop and (it - start) % self.schedule.interval == 0

    def update(self, first, last):
        """Refine after the engine has done iterations ``first`` to ``last - 1``."""
        due = [it for it in range(first, last) if self.due(it)]
        if due:
            for _ in range(self.p.steps):
                self.step(due[-1])

    def lowpassed(self, key, ob, xp=np):
        """Object array blurred by the current low-pass (cached within a refinement step)."""
        if self._lp_sigma <= 0:
            return ob
        k = (key, self._lp_sigma)
        if k not in self._lp_cache:
            self._lp_cache[k] = flyscan.lowpass_object(ob, self._lp_sigma, xp)
        return self._lp_cache[k]

    def step(self, it):
        """One Gauss-Newton step on the trajectory of every fly-scan model."""
        t0 = time.time()
        tp = self.p
        for label, fs in self.scans.items():
            scan = fs.scan
            traj = scan.trajectory
            c = traj.control_points
            sigma = flyscan.lowpass_sigma(it, self.schedule.start or 0, tp.lowpass, tp.lowpass_interval,
                                          scan.fly.delta, scan._object_storage().psize)
            self._lp_cache = {}
            self._lp_sigma = sigma
            if tp.max_step is None:
                # coarse stages may take steps of their own scale
                fs.solver.max_step = max(fs.max_step, sigma * float(np.max(scan._object_storage().psize)))
            g_nodes, H_nodes = self.node_terms(scan)
            parallel.allreduce(g_nodes)
            parallel.allreduce(H_nodes)
            if tp.rounding:
                # The node terms belong to the pixel-rounded positions the model is evaluated at.
                # Move the expansion point to the continuous positions the spline describes.
                off = scan.node_rounding(scan.fly.B @ c)
                g_nodes = g_nodes + np.einsum('nij,nj->ni', H_nodes.reshape(-1, 2, 2), off).reshape(g_nodes.shape)
            dc, info = fs.solver.step(c, g_nodes, H_nodes)

            # keep every node inside the object buffer
            for _ in range(10):
                bad = int(not scan.nodes_in_bounds(scan.fly.B @ (c + dc)))
                if parallel.allreduce(bad) == 0:
                    break
                dc *= 0.5
            else:
                dc[:] = 0.

            loss0 = loss = None
            self._lp_sigma = sigma if tp.lowpass_loss else 0.
            if tp.backtrack:
                def loss_fn(cc):
                    self.apply(scan, flyscan.Trajectory(traj.t0, traj.dtau, cc, traj.order))
                    return parallel.allreduce(float(self.loss(scan)))
                loss0 = loss_fn(c)
                dc, loss = fs.solver.backtrack(c, dc, loss_fn, loss0=loss0, max_doublings=tp.grow)

            self._lp_sigma = 0.
            self._lp_cache = {}
            new = flyscan.Trajectory(traj.t0, traj.dtau, c + dc, traj.order)
            self.apply(scan, new)

            step = float(np.sqrt((dc ** 2).sum(1)).max())
            enc = scan.fly.positions_measured
            t_pos = scan.fly.frame_times + scan.p.flyscan.position_time * scan.fly.exposure
            dev = float(np.sqrt(((new(t_pos) - enc) ** 2).sum(1).mean()))
            logger.info('Trajectory %s it %d: max step %.3e m (%.3f delta), RMS deviation from '
                        'encoder %.3e m, loss %s -> %s'
                        % (label, it, step, step / scan.fly.delta, dev,
                           '%.6e' % loss0 if loss0 is not None else '-',
                           '%.6e' % loss if loss is not None else '-'))
            if self.schedule.record:
                fs.history.append({'iteration': it, 'control_points': new.control_points.copy(),
                                   'max_step': step, 'rms_deviation_from_encoder': dev, 'lowpass_px': sigma,
                                   'loss_before': loss0, 'loss_after': loss})
        self.time += time.time() - t0

    def finalize(self):
        logger.info('Time spent in trajectory refinement: %.2f' % self.time)
        runtime = self.engine.ptycho.runtime
        rec = runtime.get('trajectory', {})
        for label, fs in self.scans.items():
            rec.setdefault(label, {'t0': fs.scan.trajectory.t0, 'dtau': fs.scan.trajectory.dtau,
                                   'order': fs.scan.trajectory.order,
                                   'initial_control_points': fs.scan.fly.c0.copy(), 'history': []})
            rec[label]['history'] += fs.history
            rec[label]['control_points'] = fs.scan.trajectory.control_points.copy()
            fs.history = []
        runtime['trajectory'] = rec

    # The three methods a backend provides, here per view from the PODs

    def node_terms(self, scan):
        saved = self._swap_lowpassed(scan)
        try:
            return self._node_terms(scan)
        finally:
            self._swap_lowpassed(scan, saved)

    def loss(self, scan):
        saved = self._swap_lowpassed(scan)
        try:
            return self._loss(scan)
        finally:
            self._swap_lowpassed(scan, saved)

    def apply(self, scan, traj):
        scan.apply_trajectory(traj)

    def _swap_lowpassed(self, scan, restore=None):
        """Replace the object storages of the scan by their blurred copies, or restore them."""
        if restore is not None:
            for st, data in restore:
                st.data = data
            return None
        if self._lp_sigma <= 0:
            return []
        seen, out = set(), []
        for pods in scan.fly.node_pods:
            for pod in pods:
                st = pod.ob_view.storage
                if st.ID not in seen:
                    seen.add(st.ID)
                    out.append((st, st.data))
                    st.data = self.lowpassed(st.ID, st.data)
        return out

    def _object_gradients(self, scan):
        """Spatial gradient (2, layers, ny, nx) of every object storage the scan's nodes use."""
        out = {}
        for pods in scan.fly.node_pods:
            for pod in pods:
                st = pod.ob_view.storage
                if st.ID not in out:
                    out[st.ID] = flyscan.object_gradient(st.data, st.psize, self.p.object_gradient)
        return out

    def _frame_weights(self, dv):
        if self.noise_model == 'poisson':
            return dv.pod.ma_view.data
        model = getattr(self.engine, 'ML_model', None)
        if model is not None:
            return model.weights[dv]
        return dv.pod.ma_view.data / (1. + dv.data)

    def _frame_model(self, dv):
        """Exit waves in detector space per POD and the unscaled model intensity."""
        f = {}
        Imodel = np.zeros(dv.shape, dtype=np.float64)
        for name, pod in dv.pods.items():
            if not pod.active:
                continue
            f[name] = pod.fw(pod.probe * pod.object)
            Imodel += u.abs2(f[name])
        return f, Imodel

    def _fic(self, dv, Imodel):
        if not self.engine.p.get('floating_intensities', False):
            return 1.0
        # same estimate as the noise model would compute at these positions
        I = dv.data
        if self.noise_model == 'gaussian':
            w = self._frame_weights(dv)
            return (w * Imodel * I).sum() / (w * Imodel ** 2).sum()
        return I.sum() / Imodel.sum()

    def _node_terms(self, scan):
        dO = self._object_gradients(scan)
        n = len(scan.fly.node_times)
        g_nodes = np.zeros((n, 2))
        H_nodes = np.zeros((n, 2, 2))
        for dv in scan.diff_views:
            if not dv.active:
                continue
            f, Imodel = self._frame_model(dv)
            R, C = flyscan.loss_weights(self.noise_model, Imodel, dv.data, self._frame_weights(dv),
                                        self._fic(dv, Imodel))
            for name, psi in f.items():
                pod = dv.pods[name]
                v = pod.ob_view
                d = dO[v.storageID][:, v.dlayer, v.dlow[0]:v.dhigh[0], v.dlow[1]:v.dhigh[1]]
                P = pod.probe
                J = flyscan.intensity_jacobian(psi, np.array([pod.fw(P * d[0]), pod.fw(P * d[1])]))
                g, H = flyscan.node_terms(J, R, C)
                g_nodes[pod.fly_row] += g
                H_nodes[pod.fly_row] += H
        return g_nodes, H_nodes

    def _loss(self, scan):
        L = 0.
        for dv in scan.diff_views:
            if not dv.active:
                continue
            f, Imodel = self._frame_model(dv)
            fic = self._fic(dv, Imodel)
            w = self._frame_weights(dv)
            if self.noise_model == 'gaussian':
                L += (w * (fic * Imodel - dv.data) ** 2).sum()
            else:
                Im = fic * Imodel + 1e-6
                L += (w * (Im - dv.data * np.log(Im))).sum()
        return L
