"""
Unit tests for the fly-scan trajectory module (ptypy.core.flyscan).
"""
import unittest
import numpy as np

from ptypy.core import flyscan as fs


def _random_traj(M=12, dtau=0.5, seed=0):
    rng = np.random.default_rng(seed)
    return fs.Trajectory(-0.3, dtau, rng.normal(size=(M, 2)))


class TrajectoryTest(unittest.TestCase):

    def test_basis_shape_and_nnz(self):
        traj = _random_traj()
        t = np.linspace(*traj.t_range, 57)
        B = traj.basis(t)
        self.assertEqual(B.shape, (57, traj.M))
        np.testing.assert_array_equal(np.diff(B.indptr), 4)

    def test_partition_of_unity(self):
        traj = _random_traj()
        t = np.linspace(*traj.t_range, 101)
        np.testing.assert_allclose(np.asarray(traj.basis(t).sum(1)).ravel(), 1.0, atol=1e-13)

    def test_c2_continuity_at_knots(self):
        traj = _random_traj()
        knots = traj.t0 + traj.dtau * np.arange(2, traj.M - 2)
        eps = 1e-6
        for f in (traj, traj.velocity):
            np.testing.assert_allclose(f(knots - eps), f(knots + eps), atol=1e-4)
        # second derivative by finite differences of the velocity
        h = 1e-4
        acc_left = (traj.velocity(knots - 1e-7) - traj.velocity(knots - 1e-7 - h)) / h
        acc_right = (traj.velocity(knots + 1e-7 + h) - traj.velocity(knots + 1e-7)) / h
        np.testing.assert_allclose(acc_left, acc_right, atol=1e-2)

    def test_velocity_matches_finite_differences(self):
        traj = _random_traj()
        t = np.linspace(traj.t_range[0] + 0.01, traj.t_range[1] - 0.01, 33)
        h = 1e-6
        fd = (traj(t + h) - traj(t - h)) / (2 * h)
        np.testing.assert_allclose(traj.velocity(t), fd, rtol=1e-6, atol=1e-6)

    def test_fit_round_trip(self):
        truth = _random_traj(M=10, dtau=0.4)
        t = np.linspace(*truth.t_range, 200)
        fit = fs.Trajectory.fit(t, truth(t), dtau=0.4)
        np.testing.assert_allclose(fit(t), truth(t), atol=1e-6)

    def test_linear_spline(self):
        rng = np.random.default_rng(3)
        traj = fs.Trajectory(-0.3, 0.5, rng.normal(size=(9, 2)), order=1)
        knots = traj.t0 + traj.dtau * np.arange(traj.M)
        self.assertEqual(traj.t_range, (knots[0], knots[-1]))
        # passes through the control points, two weights per time
        np.testing.assert_allclose(traj(knots), traj.control_points, atol=1e-12)
        t = np.linspace(knots[0] + 0.01, knots[-1] - 0.01, 41)
        B = traj.basis(t)
        np.testing.assert_array_equal(np.diff(B.indptr), 2)
        np.testing.assert_allclose(np.asarray(B.sum(1)).ravel(), 1.0, atol=1e-13)
        # constant velocity between knots
        mid = 0.5 * (knots[:-1] + knots[1:])
        np.testing.assert_allclose(traj.velocity(mid), np.diff(traj.control_points, axis=0) / traj.dtau)
        t = np.linspace(knots[0], knots[-1], 200)
        fit = fs.Trajectory.fit(t, traj(t), dtau=0.5, order=1)
        np.testing.assert_allclose(fit(t), traj(t), atol=1e-6)
        self.assertEqual(fs.Trajectory.from_dict(traj.to_dict()).order, 1)

    def test_fit_smoothness_reduces_curvature(self):
        rng = np.random.default_rng(1)
        t = np.linspace(0, 10, 400)
        s = np.stack([np.sin(t), np.cos(0.5 * t)], 1) + 0.05 * rng.normal(size=(400, 2))
        rough = fs.Trajectory.fit(t, s, dtau=0.1)
        smooth = fs.Trajectory.fit(t, s, dtau=0.1, lam_smooth=10.0)
        d2 = lambda tr: np.abs(tr.second_difference_matrix() @ tr.control_points).sum()
        self.assertLess(d2(smooth), d2(rough))

    def test_fit_covers_whole_interval(self):
        t = np.linspace(2.0, 7.3, 50)
        traj = fs.Trajectory.fit(t, np.stack([t, -t], 1), dtau=1.0)
        self.assertLessEqual(traj.t_range[0], t.min())
        self.assertGreaterEqual(traj.t_range[1], t.max())
        np.testing.assert_allclose(traj(t)[:, 0], t, atol=1e-6)

    def test_dict_round_trip(self):
        traj = _random_traj()
        t = np.linspace(*traj.t_range, 11)
        np.testing.assert_array_equal(fs.Trajectory.from_dict(traj.to_dict())(t), traj(t))

    def test_second_difference_bandwidth(self):
        D2 = fs.second_difference_matrix(9)
        self.assertEqual(D2.shape, (7, 9))
        dense = (D2.T @ D2).toarray()
        i, j = np.nonzero(dense)
        self.assertEqual(np.abs(i - j).max(), 2)


class NodeTest(unittest.TestCase):

    def test_node_times(self):
        times, fidx, kidx = fs.node_times([0., 1., 2.], 0.5, [1, 2, 4])
        np.testing.assert_array_equal(fidx, [0, 1, 1, 2, 2, 2, 2])
        np.testing.assert_array_equal(kidx, [0, 0, 1, 0, 1, 2, 3])
        np.testing.assert_allclose(times, [0.25, 1.125, 1.375, 2.0625, 2.1875, 2.3125, 2.4375])

    def test_nodes_per_frame(self):
        # straight line at unit speed
        t = np.linspace(-1, 12, 100)
        traj = fs.Trajectory.fit(t, np.stack([t, 0 * t], 1), dtau=1.0)
        frame_times = np.arange(10.)
        delta = 1.0
        # smear L << delta: one node
        np.testing.assert_array_equal(fs.nodes_per_frame(traj, frame_times, 0.01, delta), 1)
        # L = 0.8: ceil(1.6) = 2; L = 3.2: ceil(6.4) = 7
        np.testing.assert_array_equal(fs.nodes_per_frame(traj, frame_times, 0.8, delta), 2)
        np.testing.assert_array_equal(fs.nodes_per_frame(traj, frame_times, 3.2, delta), 7)
        np.testing.assert_array_equal(fs.nodes_per_frame(traj, frame_times, 3.2, delta, max_nodes=5), 5)

    def test_nodes_per_frame_accelerating(self):
        # speed ramps from 0.2 to 1.8 during a frame of path length 2 (mean speed 1).
        # ceil(2 L / delta) = 4 would leave the last slice 0.6 delta long.
        t = np.linspace(-1, 3, 400)
        x = 0.2 * t + 0.4 * t ** 2
        traj = fs.Trajectory.fit(t, np.stack([x, 0 * t], 1), dtau=0.2)
        delta = 1.0
        K = fs.nodes_per_frame(traj, [0.0], 2.0, delta, max_nodes=20)[0]
        self.assertGreater(K, 4)
        times, _, _ = fs.node_times([0.0], 2.0, [K])
        edges = np.linspace(0, 2.0, K + 1)
        slice_path = np.diff(traj(edges)[:, 0])
        self.assertLessEqual(slice_path.max(), delta / 2 + 1e-6)
        # one node fewer would break the condition
        edges = np.linspace(0, 2.0, K)
        self.assertGreater(np.diff(traj(edges)[:, 0]).max(), delta / 2)


class ResolutionTest(unittest.TestCase):

    def test_probe_resolution_from_pupil(self):
        n, psize = 128, 10e-9
        q = np.fft.fftfreq(n, psize)
        qr = np.sqrt(q[:, None] ** 2 + q[None, :] ** 2)
        qmax = 0.2 / psize
        probe = np.fft.ifft2((qr < qmax).astype(complex))
        delta = fs.estimate_probe_resolution(probe, psize)
        # 90 % of a uniform disc lies within sqrt(0.9) of the radius
        self.assertAlmostEqual(delta * 2 * qmax * np.sqrt(0.9), 1.0, delta=0.05)

    def test_resolution_from_diffraction(self):
        n, res = 128, 10e-9
        q = (np.arange(n) - n // 2) / (n * res)
        qr = np.sqrt(q[:, None] ** 2 + q[None, :] ** 2)
        qmax = 0.2 / res
        delta = fs.estimate_resolution_from_diffraction((qr < qmax).astype(float), res)
        self.assertAlmostEqual(delta * 2 * qmax * np.sqrt(0.9), 1.0, delta=0.05)

    def test_probe_gradient(self):
        n, psize = 64, 1.0
        x = np.arange(n) - n / 2
        X, Y = np.meshgrid(x, x, indexing='ij')
        probe = np.exp(-(X ** 2 + Y ** 2) / 50.) * np.exp(0.3j * X)
        g = fs.probe_gradient(probe, psize)
        np.testing.assert_allclose(g[0], probe * (-2 * X / 50. + 0.3j), atol=1e-8)
        np.testing.assert_allclose(g[1], probe * (-2 * Y / 50.), atol=1e-8)


class SolverTest(unittest.TestCase):

    def test_assembly_matches_dense(self):
        rng = np.random.default_rng(2)
        traj = _random_traj(M=8)
        t = np.sort(rng.uniform(*traj.t_range, 30))
        B = traj.basis(t)
        g = rng.normal(size=(30, 2))
        A = rng.normal(size=(30, 2, 2))
        H = A @ A.transpose(0, 2, 1)
        solver = fs.TrajectorySolver(B, traj.control_points)
        g_c, H_c = solver.assemble(g, H)
        Bd = B.toarray()
        B2 = np.kron(Bd, np.eye(2))
        Hbd = np.zeros((60, 60))
        for n in range(30):
            Hbd[2 * n:2 * n + 2, 2 * n:2 * n + 2] = H[n]
        np.testing.assert_allclose(g_c, (Bd.T @ g).ravel(), atol=1e-12)
        np.testing.assert_allclose(H_c.toarray(), B2.T @ Hbd @ B2, atol=1e-12)
        # block-heptadiagonal: control points couple to at most 3 neighbours
        i, j = np.nonzero(H_c.toarray())
        self.assertLessEqual(np.abs(i // 2 - j // 2).max(), 3)

    def test_gauss_newton_solves_quadratic(self):
        # quadratic node loss sum |B c - s_true|^2 : one GN step reaches the minimum
        rng = np.random.default_rng(3)
        truth = _random_traj(M=10)
        t = np.linspace(*truth.t_range, 80)
        B = truth.basis(t)
        c = truth.control_points + 0.1 * rng.normal(size=truth.control_points.shape)
        solver = fs.TrajectorySolver(B, c, damping=1e-10, remove_translation=False)
        s = B @ c
        g = 2 * (s - truth(t))
        H = np.broadcast_to(2 * np.eye(2), (len(t), 2, 2))
        dc, info = solver.step(c, g, H)
        np.testing.assert_allclose(B @ (c + dc), truth(t), atol=1e-6)

    def test_translation_removed_and_step_capped(self):
        rng = np.random.default_rng(4)
        traj = _random_traj(M=10)
        t = np.linspace(*traj.t_range, 80)
        B = traj.basis(t)
        g = np.tile([1.0, -2.0], (80, 1)) + 0.1 * rng.normal(size=(80, 2))
        H = np.broadcast_to(np.eye(2), (80, 2, 2))
        solver = fs.TrajectorySolver(B, traj.control_points, max_step=0.01)
        dc, info = solver.step(traj.control_points, g, H)
        np.testing.assert_allclose(dc.mean(0), 0, atol=1e-12)
        self.assertLessEqual(np.sqrt((dc ** 2).sum(1)).max(), 0.01 + 1e-12)

    def test_backtrack(self):
        loss = lambda c: float(((c - 1.0) ** 2).sum())
        solver = fs.TrajectorySolver(np.eye(4), np.zeros((4, 2)))
        c = np.zeros((4, 2))
        step, l = solver.backtrack(c, np.full((4, 2), 3.0), loss)
        np.testing.assert_allclose(step, 1.5)
        step, l = solver.backtrack(c, np.full((4, 2), -1.0), loss)
        np.testing.assert_allclose(step, 0.0)




class LowpassTest(unittest.TestCase):

    def test_lowpass_object(self):
        rng = np.random.default_rng(0)
        o = (rng.normal(size=(2, 32, 40)) + 1j * rng.normal(size=(2, 32, 40))).astype(np.complex64)
        self.assertIs(fs.lowpass_object(o, 0), o)
        b = fs.lowpass_object(o, 2.0)
        self.assertEqual(b.dtype, o.dtype)
        np.testing.assert_allclose(b.mean((-2, -1)), o.mean((-2, -1)), atol=1e-5)
        self.assertLess(np.abs(np.diff(b, axis=-1)).mean(), 0.3 * np.abs(np.diff(o, axis=-1)).mean())
        # a plane wave of frequency q is damped by exp(-2 pi^2 sigma^2 q^2)
        x = np.arange(40)
        w = np.exp(2j * np.pi * 4 * x / 40.)[None, :] * np.ones((32, 1))
        np.testing.assert_allclose(fs.lowpass_object(w, 2.0), w * np.exp(-2 * np.pi ** 2 * 4 * 0.01), atol=1e-10)

    def test_lowpass_sigma(self):
        kw = dict(start=5, lowpass=1.0, interval=20, delta=4e-7, psize=1e-7)
        self.assertEqual(fs.lowpass_sigma(5, **kw), 4.0)
        self.assertEqual(fs.lowpass_sigma(24, **kw), 4.0)
        self.assertEqual(fs.lowpass_sigma(25, **kw), 2.0)
        self.assertEqual(fs.lowpass_sigma(65, **kw), 0.5)
        self.assertEqual(fs.lowpass_sigma(85, **kw), 0.0)
        self.assertEqual(fs.lowpass_sigma(5, 5, 0.0, 20, 4e-7, 1e-7), 0.0)

if __name__ == '__main__':
    unittest.main()
