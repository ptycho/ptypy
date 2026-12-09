"""
Tests of the fly-scan trajectory refinement.
"""
import unittest
import numpy as np

import ptypy
from ptypy import utils as u
from ptypy.core import Ptycho
from ptypy.engines import by_name
from ptypy.utils import parallel
from test import utils as tu

ptypy.load_gpu_engines('serial')


def _refine(start=0, stop=None, interval=1, **kwargs):
    """position_refinement parameters for the method Trajectory."""
    return u.Param(method='Trajectory', start=start, stop=stop, interval=interval, record=True,
                   trajectory=u.Param(**kwargs))


def _engine(name, scanmodel='FlyScanFull', iterations=5, sim=None, **kwargs):
    """Ptycho with data loaded and an initialised engine after a few iterations."""
    pars = u.Param(name=name, numiter=10 ** 6, numiter_contiguous=1, ML_type='gaussian',
                   position_refinement=_refine(start=10 ** 6))
    pars.update(kwargs)
    p = tu.FlyScanParams(pars, scanmodel=scanmodel, frames_per_block=15,
                         sim=sim if sim is not None else dict(latency=0.3))
    P = Ptycho(p, level=4)
    P.runtime.iter_info = []
    eng = by_name(name)(P, p.engines.engine00)
    eng.initialize()
    eng.prepare()
    for _ in range(iterations):
        eng.iterate()
    parallel.loadmanager.reset()
    return P, eng


class TrajectoryGradientTest(unittest.TestCase):

    def _check_fd(self, name, scanmodel, ML_type='gaussian'):
        P, eng = _engine(name, scanmodel, ML_type=ML_type)
        scan = P.model.scans['FS']
        res = scan.geometries[0].resolution[0]
        st = scan._object_storage()
        # nodes on pixel centres, so one-pixel moves are exact in the integer-pixel model
        s0 = scan.node_positions()
        s_pix = st.origin + np.round((s0 - st.origin) / res) * res

        def set_nodes(s):
            # move the nodes through the engine so block engines update their addresses
            for row, pods in enumerate(scan.fly.node_pods):
                for pod in pods:
                    pod.ob_view.coord = s[row]
                    pod.ob_view.storage.update_views(pod.ob_view)
            if hasattr(eng, 'diff_info'):
                dlow = scan.node_dlow(s)
                for dID, prep, kern in eng.trajectory_refinement._blocks(scan):
                    prep.addr[:, :, 1, 1:] = dlow[prep.fly_rows]

        set_nodes(s_pix)
        g, H = eng.trajectory_refinement.node_terms(scan)
        fd = np.zeros_like(g)
        rows = np.arange(0, len(s_pix), 7)
        for row in rows:
            for a in range(2):
                e = np.zeros_like(s_pix)
                e[row, a] = res
                set_nodes(s_pix + e)
                lp = eng.trajectory_refinement.loss(scan)
                set_nodes(s_pix - e)
                lm = eng.trajectory_refinement.loss(scan)
                fd[row, a] = (lp - lm) / (2 * res)
        ga, fa = g[rows].ravel(), fd[rows].ravel()
        cos = (ga * fa).sum() / np.sqrt((ga ** 2).sum() * (fa ** 2).sum())
        self.assertGreater(cos, 0.9, 'cosine between analytic and one-pixel FD gradient %.3f' % cos)
        self.assertAlmostEqual(np.linalg.norm(ga) / np.linalg.norm(fa), 1.0, delta=0.3)
        return g, H

    def test_ML_gaussian(self):
        self._check_fd('ML', 'FlyScanFull')

    def test_ML_poisson(self):
        self._check_fd('ML', 'FlyScanFull', ML_type='poisson')

    def test_ML_serial(self):
        self._check_fd('ML_serial', 'BlockFlyScanFull')


class TrajectoryRefinementTest(unittest.TestCase):

    def test_serial_matches_numpy(self):
        P1, e1 = _engine('ML', 'FlyScanFull', floating_intensities=True)
        P2, e2 = _engine('ML_serial', 'BlockFlyScanFull', floating_intensities=True)
        g1, H1 = e1.trajectory_refinement.node_terms(P1.model.scans['FS'])
        g2, H2 = e2.trajectory_refinement.node_terms(P2.model.scans['FS'])
        np.testing.assert_allclose(g2, g1, rtol=0, atol=1e-4 * np.abs(g1).max())
        np.testing.assert_allclose(H2, H1, rtol=0, atol=1e-4 * np.abs(H1).max())
        self.assertAlmostEqual(e1.trajectory_refinement.loss(P1.model.scans['FS']) / e2.trajectory_refinement.loss(P2.model.scans['FS']),
                               1.0, places=5)

    def test_lowpass_serial_matches_numpy(self):
        P1, e1 = _engine('ML', 'FlyScanFull')
        P2, e2 = _engine('ML_serial', 'BlockFlyScanFull')
        ref = e1.trajectory_refinement.node_terms(P1.model.scans['FS'])[0]
        before = P1.obj.S['SFSG00'].data.copy()
        e1.trajectory_refinement._lp_sigma = e2.trajectory_refinement._lp_sigma = 2.0
        g1, H1 = e1.trajectory_refinement.node_terms(P1.model.scans['FS'])
        g2, H2 = e2.trajectory_refinement.node_terms(P2.model.scans['FS'])
        np.testing.assert_allclose(g2, g1, rtol=0, atol=1e-4 * np.abs(g1).max())
        np.testing.assert_allclose(H2, H1, rtol=0, atol=1e-4 * np.abs(H1).max())
        self.assertAlmostEqual(e1.trajectory_refinement.loss(P1.model.scans['FS']) / e2.trajectory_refinement.loss(P2.model.scans['FS']),
                               1.0, places=5)
        # the blur changes the gradient and leaves the object storage untouched
        self.assertGreater(np.abs(g1 - ref).max(), 1e-3 * np.abs(ref).max())
        np.testing.assert_array_equal(P1.obj.S['SFSG00'].data, before)

    def test_lowpass_schedule_is_recorded(self):
        P = self._run('ML_serial', None, 'BlockFlyScanFull', lowpass=1.0, lowpass_interval=2)
        px = [h['lowpass_px'] for h in P.runtime.trajectory['FS']['history']]
        self.assertGreater(px[0], 0)
        self.assertEqual(px[0], px[1])
        self.assertAlmostEqual(px[2], px[0] / 2)
        self.assertTrue(all(a >= b for a, b in zip(px, px[1:])))

    def _run(self, name, stop, scanmodel='FlyScanFull', refine=True, **kwargs):
        pars = u.Param(name=name, numiter=8, ML_type='gaussian')
        if refine:
            pars.position_refinement = _refine(start=0, stop=stop, **kwargs)
        p = tu.FlyScanParams(pars, scanmodel=scanmodel, frames_per_block=15, sim=dict(latency=0.3))
        P = Ptycho(p, level=5)
        parallel.loadmanager.reset()
        return P

    def test_stop_zero_reproduces_ML(self):
        for name, model in [('ML', 'FlyScanFull'), ('ML_serial', 'BlockFlyScanFull')]:
            Pf = self._run(name, 0, model)
            Pp = self._run(name, None, model, refine=False)
            np.testing.assert_array_equal(Pf.obj.S['SFSG00'].data, Pp.obj.S['SFSG00'].data)
            np.testing.assert_array_equal(Pf.probe.S['SFSG00'].data, Pp.probe.S['SFSG00'].data)

    def test_refinement_runs_and_records(self):
        P = self._run('ML_serial', None, 'BlockFlyScanFull')
        rec = P.runtime.trajectory['FS']
        self.assertEqual(len(rec['history']), 8)
        scan = P.model.scans['FS']
        np.testing.assert_array_equal(rec['control_points'], scan.trajectory.control_points)
        # views follow the refined trajectory after finalize
        s = scan.node_positions()
        np.testing.assert_allclose(scan.fly.node_pods[3][0].ob_view.coord, s[3])

    def test_DM_matches_serial(self):
        cp = {}
        for name, model in (('DM', 'FlyScanFull'), ('DM_serial', 'BlockFlyScanFull')):
            tr = _refine(start=1, interval=1, lowpass=0.5, lowpass_interval=3)
            p = tu.FlyScanParams(u.Param(name=name, numiter=6, position_refinement=tr),
                                 scanmodel=model, sim=dict(latency=0.3))
            P = Ptycho(p, level=5)
            parallel.loadmanager.reset()
            rec = P.runtime.trajectory['FS']
            self.assertEqual(len(rec['history']), 5)
            cp[name] = rec['control_points']
            res = P.model.scans['FS'].geometries[0].resolution[0]
            self.assertGreater(np.abs(cp[name] - rec['initial_control_points']).max(), 0)
        np.testing.assert_allclose(cp['DM'], cp['DM_serial'], atol=1e-2 * res)

    def test_DM_serial_refines_and_hands_over(self):
        # DM with trajectory refinement, then ML refinement continues from the refined path
        p = tu.FlyScanParams(u.Param(name='DM_serial', numiter=6,
                                     position_refinement=_refine(start=1, interval=1, lowpass=0.5, lowpass_interval=3)),
                             scanmodel='BlockFlyScanFull', frames_per_block=15, sim=dict(latency=0.3))
        p.engines.engine01 = u.Param(name='ML_serial', numiter=3, ML_type='gaussian',
                                     position_refinement=_refine(start=0, interval=1))
        P = Ptycho(p, level=5)
        parallel.loadmanager.reset()
        rec = P.runtime.trajectory['FS']
        self.assertEqual(len(rec['history']), 5 + 3)
        self.assertGreater(rec['history'][0]['lowpass_px'], 0)
        scan = P.model.scans['FS']
        np.testing.assert_array_equal(rec['control_points'], scan.trajectory.control_points)
        self.assertTrue(np.isfinite(P.obj.S['SFSG00'].data).all())
        moved = np.abs(rec['history'][4]['control_points'] - rec['initial_control_points']).max()
        self.assertGreater(moved, 0)

    def test_refuses_euclid(self):
        with self.assertRaises(NotImplementedError):
            _engine('ML', ML_type='euclid', iterations=0)


if __name__ == '__main__':
    unittest.main()
