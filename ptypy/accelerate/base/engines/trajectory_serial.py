# -*- coding: utf-8 -*-
"""
Fly-scan trajectory refinement for the serial (block-based numpy) engines.

It mirrors the data flow of the cupy version so the GPU code can be checked
against it on machines without a GPU.

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import numpy as np

from ptypy.core import flyscan
from ptypy.engines.trajectory import TrajectoryRefinement
from ptypy.accelerate.base.kernels import FlyScanGradKernel, GradientDescentKernel

__all__ = ['TrajectoryRefinementSerial', 'accumulate_node_terms']


def accumulate_node_terms(scan, fly_rows, out, g_nodes, H_nodes):
    """
    Add per-POD kernel output ``out`` (pixel units, rows in addr order) to the
    node gradients (N, 2) and curvatures (N, 2, 2) in metres.
    """
    psize = np.asarray(scan._object_storage().psize, dtype=np.float64)
    rows = fly_rows.ravel()
    o = np.asarray(out[:len(rows)], dtype=np.float64)
    np.add.at(g_nodes, rows, o[:, :2] / psize)
    H = np.empty((len(rows), 2, 2))
    H[:, 0, 0] = o[:, 2] / (psize[0] * psize[0])
    H[:, 0, 1] = H[:, 1, 0] = o[:, 3] / (psize[0] * psize[1])
    H[:, 1, 1] = o[:, 4] / (psize[1] * psize[1])
    np.add.at(H_nodes, rows, H)


class TrajectoryRefinementSerial(TrajectoryRefinement):
    """
    Trajectory refinement on the address arrays and kernels of the serial
    engines (gaussian noise model). The nodes are moved by rewriting the object
    rows of the addresses. The views follow when the engine finishes.
    """

    def __init__(self, engine):
        super(TrajectoryRefinementSerial, self).__init__(engine)
        if self.noise_model != 'gaussian':
            raise NotImplementedError('Trajectory refinement in %s supports ML_type gaussian only' % engine.p.name)

    def finalize(self):
        for fs in self.scans.values():
            fs.scan.apply_trajectory()
        super(TrajectoryRefinementSerial, self).finalize()

    def _blocks(self, scan):
        """(dID, prep, kern) of the scan's blocks, set up for refinement on first use."""
        out = []
        for dID, prep in self.engine.diff_info.items():
            if prep.label != scan.label:
                continue
            kern = self.engine.kernels[prep.label]
            if 'FGK' not in kern:
                self._setup_kernels(kern, scan.pods_per_view)
            if 'fly_rows' not in prep:
                # node row of every POD in addr order (frames x modes), as in serialize_array_access
                views = [self.engine.di.V[vID] for vID in prep.view_IDs]
                prep.fly_rows = np.array([[pod.fly_row for pod in v.pods.values()] for v in views], dtype=int)
                self._setup_block(dID, prep)
            out.append((dID, prep, kern))
        return out

    def _setup_kernels(self, kern, nmodes):
        if 'GDK' not in kern:
            # projection engines have no gradient kernel and line-search buffers
            kern.a = np.zeros_like(kern.aux)
            kern.b = np.zeros_like(kern.aux)
            kern.GDK = GradientDescentKernel(kern.aux, nmodes)
            kern.GDK.allocate()
        kern.FGK = FlyScanGradKernel(kern.aux, nmodes)
        kern.FGK.allocate()
        kern.fly_out = np.zeros((kern.aux.shape[0], 5), dtype=np.float64)

    def _setup_block(self, dID, prep):
        if 'weights' not in prep:
            # projection engines: intensities and gaussian weights as in the ML engines
            prep.I = self.engine.di.S[dID].data.astype(np.float32)
            prep.weights = (prep.ma / (1. + prep.I)).astype(np.float32)
            prep.float_intens_coeff = np.ones((prep.I.shape[0],), dtype=np.float32)

    def forward(self, kern, prep, out, ob, pr):
        """Exit waves of probe times ob for all PODs of a block, propagated to the detector, into out."""
        kern.AWK.build_aux_no_ex(out, prep.addr, ob, pr, add=False)
        out[:] = kern.FW(out)

    def _model_wave(self, kern, prep, ob, pr):
        """Propagated exit waves into kern.aux, (floating) model intensity into GDK.npy.Imodel."""
        self.forward(kern, prep, kern.aux, ob, pr)
        kern.GDK.make_model(kern.aux, prep.addr)
        if self.engine.p.get('floating_intensities', False):
            kern.GDK.floating_intensity(prep.addr, prep.weights, prep.I, prep.float_intens_coeff)

    def node_terms(self, scan):
        eng = self.engine
        n = len(scan.fly.node_times)
        g_nodes = np.zeros((n, 2))
        H_nodes = np.zeros((n, 2, 2))
        dO = {}
        for dID, prep, kern in self._blocks(scan):
            pID, oID, eID = prep.poe_IDs
            ob = self.lowpassed(oID, eng.ob.S[oID].data)
            pr = eng.pr.S[pID].data
            if oID not in dO:
                # pixel units, converted to metres in accumulate_node_terms
                dO[oID] = flyscan.object_gradient(ob, 1.0, self.p.object_gradient).astype(ob.dtype)
            self._model_wave(kern, prep, ob, pr)
            self.forward(kern, prep, kern.a, dO[oID][0], pr)
            self.forward(kern, prep, kern.b, dO[oID][1], pr)
            kern.FGK.node_terms(kern.aux, kern.a, kern.b, kern.GDK.npy.Imodel, prep.I, prep.weights,
                                prep.float_intens_coeff, kern.fly_out)
            accumulate_node_terms(scan, prep.fly_rows, kern.fly_out, g_nodes, H_nodes)
        return g_nodes, H_nodes

    def loss(self, scan):
        eng = self.engine
        L = 0.
        for dID, prep, kern in self._blocks(scan):
            pID, oID, eID = prep.poe_IDs
            self._model_wave(kern, prep, self.lowpassed(oID, eng.ob.S[oID].data), eng.pr.S[pID].data)
            err = np.zeros((prep.I.shape[0],), dtype=np.float32)
            kern.GDK.main(kern.aux, prep.addr, prep.weights, prep.I)
            kern.GDK.error_reduce(prep.addr, err)
            L += err.astype(np.float64).sum()
        return L

    def apply(self, scan, traj):
        scan.trajectory = traj
        dlow = scan.node_dlow()
        for dID, prep, kern in self._blocks(scan):
            prep.addr[:, :, 1, 1:] = dlow[prep.fly_rows]
