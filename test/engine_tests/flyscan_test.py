"""
Fly-scan models and trajectory refinement.
"""
import unittest
import numpy as np

import ptypy
from ptypy import utils as u
from ptypy.core import Ptycho
from ptypy.engines import by_name
from ptypy.utils import parallel

ptypy.load_gpu_engines('serial')


def _params(engine, scanmodel='FlyScanFull', frames_per_block=100000):
    """A small simulated fly scan."""
    p = u.Param()
    p.frames_per_block = frames_per_block
    p.verbose_level = 'critical'
    p.io = u.Param(rfile=None, interaction=u.Param(active=False),
                   autosave=u.Param(active=False), autoplot=u.Param(active=False))
    p.scans = u.Param()
    p.scans.FS = u.Param(name=scanmodel)
    p.scans.FS.data = u.Param(name='FlyScanSim', shape=32, lines=3, line_length=1.5,
                              line_spacing=0.25, step=0.15, frame_period=1.0, exposure_time=0.9,
                              turnaround_time=2.0, latency=0.3, psize=172e-6, distance=7.0,
                              energy=6.2, photons=1e7, save=None)
    p.scans.FS.flyscan = u.Param(exposure_time=0.9, frame_period=1.0, knot_spacing=1.0)
    p.engines = u.Param(engine00=engine)
    return p


def _run(*args, level=5, **kwargs):
    P = Ptycho(_params(*args, **kwargs), level=level)
    parallel.loadmanager.reset()
    return P


class FlyScanTest(unittest.TestCase):

    def test_pod_layout(self):
        P = _run(u.Param(name='DM', numiter=1), level=4)
        scan = P.model.scans['FS']
        fly = scan.fly
        self.assertEqual(len(P.pods), fly.K.sum())
        for dv in P.diff.views.values():
            self.assertEqual(len(dv.pods), fly.K[dv.layer])
        s = scan.node_positions()
        for row, pods in enumerate(fly.node_pods):
            np.testing.assert_allclose(pods[0].ob_view.coord, s[row])
        # the fitted trajectory reproduces the scan positions
        t = fly.frame_times + 0.5 * fly.exposure
        np.testing.assert_allclose(scan.trajectory(t), scan.ptyscan.load_positions(), atol=0.02 * fly.delta)

    def _check_gradient(self, name, scanmodel):
        """Node gradients against finite differences of the loss with one-pixel moves."""
        P = _run(u.Param(name=name, numiter=10 ** 6, numiter_contiguous=1, ML_type='gaussian',
                         position_refinement=u.Param(method='Trajectory', start=10 ** 6)),
                 scanmodel=scanmodel, frames_per_block=15, level=4)
        P.runtime.iter_info = []
        eng = by_name(name)(P, P.p.engines.engine00)
        eng.initialize()
        eng.prepare()
        for _ in range(5):
            eng.iterate()
        parallel.loadmanager.reset()

        scan = P.model.scans['FS']
        refinement = eng.trajectory_refinement
        res = scan.geometries[0].resolution[0]
        origin = scan._object_storage().origin

        def set_nodes(s):
            for row, pods in enumerate(scan.fly.node_pods):
                for pod in pods:
                    pod.ob_view.coord = s[row]
                    pod.ob_view.storage.update_views(pod.ob_view)
            if hasattr(eng, 'diff_info'):
                dlow = scan.node_dlow(s)
                for dID, prep, kern in refinement._blocks(scan):
                    prep.addr[:, :, 1, 1:] = dlow[prep.fly_rows]

        # nodes on pixel centres, so that the moves are exact
        s0 = origin + np.round((scan.node_positions() - origin) / res) * res
        set_nodes(s0)
        g = refinement.node_terms(scan)[0]
        rows = np.arange(0, len(s0), 7)
        fd = np.zeros((len(rows), 2))
        for i, row in enumerate(rows):
            for a in range(2):
                e = np.zeros_like(s0)
                e[row, a] = res
                set_nodes(s0 + e)
                fd[i, a] = refinement.loss(scan)
                set_nodes(s0 - e)
                fd[i, a] -= refinement.loss(scan)
        fd /= 2 * res
        g = g[rows]
        cos = (g * fd).sum() / (np.linalg.norm(g) * np.linalg.norm(fd))
        self.assertGreater(cos, 0.9)
        self.assertAlmostEqual(np.linalg.norm(g) / np.linalg.norm(fd), 1.0, delta=0.3)

    def test_gradient_ML(self):
        self._check_gradient('ML', 'FlyScanFull')

    def test_gradient_ML_serial(self):
        self._check_gradient('ML_serial', 'BlockFlyScanFull')

    def test_refinement_DM_matches_serial(self):
        cp = []
        for name, model in (('DM', 'FlyScanFull'), ('DM_serial', 'BlockFlyScanFull')):
            refine = u.Param(method='Trajectory', start=1, interval=1, record=True,
                             trajectory=u.Param(lowpass=0.5, lowpass_interval=3))
            P = _run(u.Param(name=name, numiter=6, position_refinement=refine), scanmodel=model)
            rec = P.runtime.trajectory['FS']
            self.assertEqual(len(rec['history']), 5)
            self.assertGreater(np.abs(rec['control_points'] - rec['initial_control_points']).max(), 0)
            cp.append(rec['control_points'])
        res = P.model.scans['FS'].geometries[0].resolution[0]
        np.testing.assert_allclose(cp[0], cp[1], atol=1e-2 * res)


if __name__ == '__main__':
    unittest.main()
