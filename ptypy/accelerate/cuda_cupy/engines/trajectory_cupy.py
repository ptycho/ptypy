# -*- coding: utf-8 -*-
"""
Fly-scan trajectory refinement for the cupy engines.

For a refinement step each block of frames needs one model propagation and
two more propagations of ``P * dO/dr``, built with the regular auxiliary-wave
kernel, followed by one reduction kernel per POD. The node gradients and
curvatures go to the host, where the small sparse Gauss-Newton system is
solved. The new node positions are written back into the object rows of the
address arrays.

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import numpy as np
import cupy as cp

from ptypy.accelerate.base.engines.trajectory_serial import TrajectoryRefinementSerial, accumulate_node_terms
from ..kernels import FlyScanGradKernel, GradientDescentKernel

__all__ = ['TrajectoryRefinementCupy']


def _object_gradient_gpu(ob, method):
    """Gradient (2, layers, ny, nx) of a cupy object array in pixel units."""
    out = cp.zeros((2,) + ob.shape, dtype=ob.dtype)
    if method == 'central':
        out[0][..., 1:-1, :] = (ob[..., 2:, :] - ob[..., :-2, :]) * 0.5
        out[1][..., :, 1:-1] = (ob[..., :, 2:] - ob[..., :, :-2]) * 0.5
        return out
    q0 = cp.fft.fftfreq(ob.shape[-2]).astype(np.float32)[:, None]
    q1 = cp.fft.fftfreq(ob.shape[-1]).astype(np.float32)[None, :]
    fo = cp.fft.fft2(ob)
    out[0] = cp.fft.ifft2(fo * (2j * np.pi * q0)).astype(ob.dtype)
    out[1] = cp.fft.ifft2(fo * (2j * np.pi * q1)).astype(ob.dtype)
    return out


class TrajectoryRefinementCupy(TrajectoryRefinementSerial):
    """Trajectory refinement on the device arrays and kernels of the cupy engines."""

    def _setup_kernels(self, kern, nmodes):
        queue = self.engine.queue
        if 'GDK' not in kern:
            # projection engines have no gradient kernel and line-search buffers
            kern.a = cp.zeros_like(kern.aux)
            kern.b = cp.zeros_like(kern.aux)
            kern.GDK = GradientDescentKernel(kern.aux, nmodes, queue=queue, math_type="double")
            kern.GDK.allocate()
        kern.FGK = FlyScanGradKernel(kern.aux, nmodes, queue=queue)
        kern.fly_out = cp.zeros((kern.aux.shape[0], 5), dtype=np.float64)
        kern.fly_err = cp.zeros((kern.aux.shape[0] // nmodes,), dtype=np.float32)

    def _setup_block(self, dID, prep):
        eng = self.engine
        if getattr(eng, 'w_data', None) is not None:
            return
        # projection engines: intensities and gaussian weights as in the ML engines
        prep.fic_gpu = cp.ones((prep.mag.shape[0],), dtype=np.float32)
        if getattr(eng, 'mag_data', None) is None:
            # all blocks stay on the device
            prep.I_gpu = (prep.mag * prep.mag).astype(np.float32)
            prep.w_gpu = (eng.ma.S[dID].gpu / (1. + prep.I_gpu)).astype(np.float32)

    def _block_data(self, dID, prep):
        """Weights and intensities of a block on the device, and the handles to release them."""
        eng = self.engine
        if getattr(eng, 'w_data', None) is None:
            if getattr(eng, 'mag_data', None) is None:
                return prep.w_gpu, prep.I_gpu, ()
            # stream engines keep the blocks on the host
            I = cp.asarray(prep.mag)
            I *= I
            return (cp.asarray(prep.ma) / (1. + I)).astype(np.float32), I, ()
        ev_w, w, data_w = eng.w_data.to_gpu(prep.weights, dID, eng.qu_htod)
        ev_I, I, data_I = eng.I_data.to_gpu(prep.I, dID, eng.qu_htod)
        eng.queue.wait_event(ev_w)
        eng.queue.wait_event(ev_I)
        return w, I, (data_w, data_I)

    def _release(self, handles):
        for h in handles:
            h.record_done(self.engine.queue, 'compute')

    def forward(self, kern, prep, out, ob, pr):
        """Exit waves of probe times ob for all PODs of a block, propagated to the detector, into out."""
        kern.AWK.build_aux_no_ex(out, prep.addr_gpu, ob, pr, add=False)
        kern.PROP.fw(out, out)

    def _model_wave(self, kern, prep, ob, pr, w, I):
        self.forward(kern, prep, kern.aux, ob, pr)
        kern.GDK.make_model(kern.aux, prep.addr_gpu)
        if self.engine.p.get('floating_intensities', False):
            kern.GDK.floating_intensity(prep.addr_gpu, w, I, prep.fic_gpu)

    def node_terms(self, scan):
        eng = self.engine
        n = len(scan.fly.node_times)
        g_nodes = np.zeros((n, 2))
        H_nodes = np.zeros((n, 2, 2))
        dO = {}
        for dID, prep, kern in self._blocks(scan):
            pID, oID, eID = prep.poe_IDs
            eng.queue.use()
            ob = self.lowpassed(oID, eng.ob.S[oID].gpu, cp)
            pr = eng.pr.S[pID].gpu
            if oID not in dO:
                dO[oID] = _object_gradient_gpu(ob, self.p.object_gradient)
            w, I, handles = self._block_data(dID, prep)
            self._model_wave(kern, prep, ob, pr, w, I)
            self.forward(kern, prep, kern.a, dO[oID][0], pr)
            self.forward(kern, prep, kern.b, dO[oID][1], pr)
            kern.FGK.node_terms(kern.aux, kern.a, kern.b, kern.GDK.gpu.Imodel, I, w, prep.fic_gpu,
                                kern.fly_out)
            self._release(handles)
            npods = prep.fly_rows.size
            accumulate_node_terms(scan, prep.fly_rows, kern.fly_out[:npods].get(), g_nodes, H_nodes)
        return g_nodes, H_nodes

    def loss(self, scan):
        eng = self.engine
        L = 0.
        for dID, prep, kern in self._blocks(scan):
            pID, oID, eID = prep.poe_IDs
            w, I, handles = self._block_data(dID, prep)
            eng.queue.use()
            self._model_wave(kern, prep, self.lowpassed(oID, eng.ob.S[oID].gpu, cp), eng.pr.S[pID].gpu, w, I)
            kern.GDK.main(kern.aux, prep.addr_gpu, w, I)
            err = kern.fly_err[:I.shape[0]]
            kern.GDK.error_reduce(prep.addr_gpu, err)
            self._release(handles)
            L += float(err.astype(np.float64).sum().get())
        return L

    def apply(self, scan, traj):
        """Rewrite the object rows of the host and device addresses."""
        eng = self.engine
        scan.trajectory = traj
        dlow = scan.node_dlow()
        use_tiles = (not eng.p.probe_update_cuda_atomics) or (not eng.p.object_update_cuda_atomics)
        eng.queue.synchronize()
        for dID, prep, kern in self._blocks(scan):
            prep.addr[:, :, 1, 1:] = dlow[prep.fly_rows]
            prep.addr_gpu.set(prep.addr)
            if use_tiles:
                prep.addr2 = np.ascontiguousarray(np.transpose(prep.addr, (2, 3, 0, 1)))
                prep.addr2_gpu.set(prep.addr2)
