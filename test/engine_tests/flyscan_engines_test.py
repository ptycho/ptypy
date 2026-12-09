"""
Fly-scan models with the standard engines.
"""
import unittest
import numpy as np

from ptypy import utils as u
from ptypy.core import Ptycho
from ptypy.utils import parallel
from test import utils as tu


def _run(engine, level=5, **kwargs):
    p = tu.FlyScanParams(engine, **kwargs)
    P = Ptycho(p, level=level)
    parallel.loadmanager.reset()
    return P


class FlyScanModelTest(unittest.TestCase):

    def test_pod_layout(self):
        P = _run(u.Param(name='DM', numiter=1), level=4)
        scan = P.model.scans['FS']
        sim = scan.ptyscan
        fly = scan.fly
        self.assertEqual(len(fly.K), sim.num_frames)
        self.assertEqual(len(P.pods), fly.K.sum())
        # every frame owns K_j PODs sharing one diffraction view
        for dv in P.diff.views.values():
            self.assertEqual(len(dv.pods), fly.K[dv.layer])
        # node views sit at the trajectory positions
        s = scan.node_positions()
        for row, pods in enumerate(fly.node_pods):
            np.testing.assert_allclose(pods[0].ob_view.coord, s[row])
        # the fitted trajectory reproduces the encoder positions
        t = fly.frame_times + 0.5 * fly.exposure
        np.testing.assert_allclose(scan.trajectory(t), sim.load_positions(), atol=0.02 * fly.delta)

    def test_probe_scaling(self):
        P = _run(u.Param(name='DM', numiter=1), level=4)
        scan = P.model.scans['FS']
        power = u.norm2(P.probe.S['SFSG00'].data)
        self.assertAlmostEqual(power * scan.fly.K.mean() / scan.diff.max_power, 1.0, places=2)

    def test_apply_trajectory(self):
        P = _run(u.Param(name='DM', numiter=1), level=4)
        scan = P.model.scans['FS']
        traj = scan.trajectory.copy()
        traj.control_points += np.array([2e-8, -3e-8])
        scan.apply_trajectory(traj)
        s = scan.node_positions()
        pod = scan.fly.node_pods[5][0]
        np.testing.assert_allclose(pod.ob_view.coord, s[5])
        self.assertTrue(scan.nodes_in_bounds(s))

    def test_chunked_loading(self):
        P = _run(u.Param(name='DM', numiter=1), level=4, scanmodel='BlockFlyScanFull', frames_per_block=17)
        scan = P.model.scans['FS']
        self.assertGreater(len(P.diff.storages), 1)
        self.assertEqual(len(P.pods), scan.fly.K.sum())
        self.assertTrue(all(len(p) == 1 for p in scan.fly.node_pods))

    def test_position_refinement_refused(self):
        with self.assertRaises(RuntimeError):
            _run(u.Param(name='DM', numiter=1, position_refinement=True))


class FlyScanEnginesTest(unittest.TestCase):

    def _check_converges(self, P):
        err = [it['error'][1] for it in P.runtime.iter_info]
        self.assertTrue(np.all(np.isfinite(err)))
        self.assertLess(err[-1], err[0])

    def test_DM(self):
        self._check_converges(_run(u.Param(name='DM', numiter=10)))

    def test_RAAR(self):
        self._check_converges(_run(u.Param(name='RAAR', numiter=10)))

    def test_ML_gaussian(self):
        self._check_converges(_run(u.Param(name='ML', numiter=10, ML_type='gaussian')))

    def test_ML_poisson(self):
        self._check_converges(_run(u.Param(name='ML', numiter=30, ML_type='poisson')))

    def test_ML_block_model(self):
        self._check_converges(_run(u.Param(name='ML', numiter=10), scanmodel='BlockFlyScanFull',
                                   frames_per_block=20))

    def test_grad_models_share_exit_buffer(self):
        # one exit buffer for all frames, same ML result
        import ptypy
        ptypy.load_gpu_engines('serial')
        for full, grad, engine in (('FlyScanFull', 'FlyScanGradFull', 'ML'),
                                   ('BlockFlyScanFull', 'BlockFlyScanGradFull', 'ML_serial')):
            Pf = _run(u.Param(name=engine, numiter=5), scanmodel=full, frames_per_block=20)
            Pg = _run(u.Param(name=engine, numiter=5), scanmodel=grad, frames_per_block=20)
            nf = sum(s.data.shape[0] for s in Pf.exit.storages.values())
            ng = sum(s.data.shape[0] for s in Pg.exit.storages.values())
            self.assertEqual(nf, len(Pf.pods))
            self.assertLess(ng, nf)
            np.testing.assert_array_equal(Pg.obj.S['SFSG00'].data, Pf.obj.S['SFSG00'].data)

    def test_grad_model_refused_by_DM(self):
        with self.assertRaises(Exception):
            _run(u.Param(name='DM', numiter=1), scanmodel='FlyScanGradFull')

    def test_linear_trajectory(self):
        P = _run(u.Param(name='DM', numiter=10), flyscan=dict(spline_order=1))
        self.assertEqual(P.model.scans['FS'].trajectory.order, 1)
        self._check_converges(P)

    def test_two_probe_modes(self):
        P = _run(u.Param(name='DM', numiter=5), num_probe_modes=2)
        self.assertEqual(len(P.pods), 2 * P.model.scans['FS'].fly.K.sum())
        self._check_converges(P)


if __name__ == '__main__':
    unittest.main()
