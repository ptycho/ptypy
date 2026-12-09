"""
Tests of the GPU fly-scan trajectory refinement against the serial version.
"""
import unittest
import numpy as np

from . import CupyCudaTest, have_cupy

if have_cupy():
    import cupy as cp
    import ptypy
    from ptypy import utils as u
    from ptypy.core import Ptycho
    from ptypy.engines import by_name
    from ptypy.utils import parallel
    from ptypy.accelerate.base.kernels import FlyScanGradKernel as npFGK
    from ptypy.accelerate.cuda_cupy.kernels import FlyScanGradKernel
    from test import utils as tu
    ptypy.load_gpu_engines('cupy')
    ptypy.load_gpu_engines('serial')


def _refine(start=0, stop=None, interval=1, **kwargs):
    """position_refinement parameters for the method Trajectory."""
    return u.Param(method='Trajectory', start=start, stop=stop, interval=interval, record=True,
                   trajectory=u.Param(**kwargs))


class FlyScanGradKernelTest(CupyCudaTest):

    def test_node_terms_matches_numpy(self):
        rng = np.random.default_rng(0)
        nframes, nmodes, M, N = 5, 3, 32, 32
        sh = (nframes * nmodes, M, N)
        c = lambda: (rng.normal(size=sh) + 1j * rng.normal(size=sh)).astype(np.complex64)
        f, a, b = c(), c(), c()
        Imodel = rng.uniform(1, 5, size=(nframes, M, N)).astype(np.float32)
        I = rng.uniform(1, 5, size=(nframes, M, N)).astype(np.float32)
        w = rng.uniform(0, 1, size=(nframes, M, N)).astype(np.float32)
        fic = rng.uniform(0.8, 1.2, size=nframes).astype(np.float32)

        out_np = np.zeros((nframes * nmodes, 5))
        K = npFGK(f, nmodes)
        K.node_terms(f, a, b, Imodel, I, w, fic, out_np)

        out_gpu = cp.zeros((nframes * nmodes, 5), dtype=np.float64)
        G = FlyScanGradKernel(cp.asarray(f), nmodes, queue=self.stream)
        G.node_terms(cp.asarray(f), cp.asarray(a), cp.asarray(b), cp.asarray(Imodel), cp.asarray(I),
                     cp.asarray(w), cp.asarray(fic), out_gpu)
        np.testing.assert_allclose(out_gpu.get(), out_np, rtol=1e-5, atol=1e-6 * np.abs(out_np).max())


def _engine(name, iterations=0, **kwargs):
    pars = u.Param(name=name, numiter=10 ** 6, numiter_contiguous=1, ML_type='gaussian',
                   position_refinement=_refine(start=10 ** 6))
    pars.update(kwargs)
    p = tu.FlyScanParams(pars, scanmodel='BlockFlyScanFull', frames_per_block=15, sim=dict(latency=0.3))
    P = Ptycho(p, level=4)
    P.runtime.iter_info = []
    eng = by_name(name)(P, p.engines.engine00)
    eng.initialize()
    eng.prepare()
    for _ in range(iterations):
        eng.iterate()
    return P, eng


@unittest.skipIf(not have_cupy(), "no cupy available")
class TrajectoryRefinementCupyTest(unittest.TestCase):

    def tearDown(self):
        parallel.loadmanager.reset()

    def _compare(self, rtol, **kwargs):
        # bring the serial engine to a non-trivial state, then give the GPU
        # engine exactly the same object and probe
        Ps, es = _engine('ML_serial', 4, **kwargs)
        parallel.loadmanager.reset()
        Pc, ec = _engine('ML_cupy', 0, **kwargs)
        for cs, cc in ((Ps.obj, Pc.obj), (Ps.probe, Pc.probe)):
            for name, s in cs.S.items():
                cc.S[name].gpu.set(np.ascontiguousarray(s.data.astype(cc.S[name].gpu.dtype)))
        gs, Hs = es.trajectory_refinement.node_terms(Ps.model.scans['FS'])
        gc, Hc = ec.trajectory_refinement.node_terms(Pc.model.scans['FS'])
        np.testing.assert_allclose(gc, gs, rtol=0, atol=rtol * np.abs(gs).max())
        np.testing.assert_allclose(Hc, Hs, rtol=0, atol=rtol * np.abs(Hs).max())
        Ls = es.trajectory_refinement.loss(Ps.model.scans['FS'])
        Lc = ec.trajectory_refinement.loss(Pc.model.scans['FS'])
        self.assertAlmostEqual(Lc / Ls, 1.0, delta=rtol)

    def test_node_terms(self):
        self._compare(1e-4)

    def test_node_terms_floating_intensities(self):
        self._compare(1e-4, floating_intensities=True)

    def test_node_terms_central_differences(self):
        self._compare(1e-4, position_refinement=_refine(start=10 ** 6, object_gradient='central'))

    def test_refinement_end_to_end(self):
        pars = u.Param(name='ML_cupy', numiter=12, ML_type='gaussian',
                       position_refinement=_refine(start=0, interval=2, damping=0.3))
        p = tu.FlyScanParams(pars, scanmodel='BlockFlyScanFull', frames_per_block=15, sim=dict(latency=0.3))
        P = Ptycho(p, level=5)
        rec = P.runtime.trajectory['FS']
        self.assertEqual(len(rec['history']), 6)
        scan = P.model.scans['FS']
        np.testing.assert_allclose(scan.fly.node_pods[4][0].ob_view.coord, scan.node_positions()[4])
        self.assertTrue(np.all(np.isfinite(P.obj.S['SFSG00'].data)))

    def test_stop_zero_reproduces_ML_cupy(self):
        out = {}
        for refine in (True, False):
            pars = u.Param(name='ML_cupy', numiter=6, ML_type='gaussian')
            if refine:
                pars.position_refinement = _refine(start=0, stop=0)
            p = tu.FlyScanParams(pars, scanmodel='BlockFlyScanFull', frames_per_block=15, sim=dict(latency=0.3))
            out[refine] = Ptycho(p, level=5).obj.S['SFSG00'].data.copy()
            parallel.loadmanager.reset()
        # object updates use atomics on the GPU, so allow for float32 round-off
        np.testing.assert_allclose(out[True], out[False], rtol=0, atol=1e-5)

    def test_DM_cupy_matches_serial(self):
        cpts = {}
        for name in ('DM_serial', 'DM_cupy'):
            tr = _refine(start=1, interval=1, lowpass=0.5, lowpass_interval=3)
            p = tu.FlyScanParams(u.Param(name=name, numiter=6, position_refinement=tr),
                                 scanmodel='BlockFlyScanFull', frames_per_block=15, sim=dict(latency=0.3))
            P = Ptycho(p, level=5)
            parallel.loadmanager.reset()
            rec = P.runtime.trajectory['FS']
            self.assertEqual(len(rec['history']), 5)
            cpts[name] = rec['control_points']
            res = P.model.scans['FS'].geometries[0].resolution[0]
        np.testing.assert_allclose(cpts['DM_cupy'], cpts['DM_serial'], atol=0.05 * res)


if __name__ == '__main__':
    unittest.main()
