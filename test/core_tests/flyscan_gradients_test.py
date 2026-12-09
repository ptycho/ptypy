"""
Finite-difference checks of the fly-scan position derivatives.

A tiny standalone forward model (no ptypy views): smooth probe, band-limited
random object shifted exactly by a Fourier phase ramp, and a far-field
propagator with the same structure as ptypy's (quadratic pre-phase, fft,
post-phase). Everything is in float64 and pixel units.
"""
import unittest
import numpy as np

from ptypy.core import flyscan as fs

N_OBJ = 96      # object grid
N = 32          # probe / frame grid
LZ = 900.0      # lambda * z in px^2 units, gives a noticeable quadratic phase


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    # band-limited object (|q| < 1/6 cycles per pixel)
    q = np.fft.fftfreq(N_OBJ)
    qr = np.sqrt(q[:, None] ** 2 + q[None, :] ** 2)
    spec = (rng.normal(size=(N_OBJ, N_OBJ)) + 1j * rng.normal(size=(N_OBJ, N_OBJ))) * (qr < 1 / 6.)
    obj = np.exp(0.5j * np.fft.ifft2(spec).real * 20) * (1 + 0.2 * np.fft.ifft2(spec).imag * 20)
    # smooth probe that decays to zero at the window edge
    x = np.arange(N) - N / 2
    X, Y = np.meshgrid(x, x, indexing='ij')
    probe = 30 * np.exp(-(X ** 2 + Y ** 2) / (2 * 3.0 ** 2)) * np.exp(1j * (0.02 * X ** 2 - 0.01 * X * Y))
    pre = np.exp(1j * np.pi * (X ** 2 + Y ** 2) / LZ)
    post = np.exp(1j * 0.3 * np.arange(N))[None, :] * np.ones((N, 1))
    fw = lambda w: post * np.fft.fft2(pre * w) / N
    return obj, probe, fw, (X, Y)


def _object_window(obj, c):
    """Object view at continuous coordinate c (2,) [px]: obj(r + c), exact for band-limited obj."""
    q = np.fft.fftfreq(N_OBJ)
    ramp = np.exp(2j * np.pi * (q[:, None] * c[0] + q[None, :] * c[1]))
    shifted = np.fft.ifft2(np.fft.fft2(obj) * ramp)
    o0 = N_OBJ // 2 - N // 2
    return shifted[o0:o0 + N, o0:o0 + N]


def _object_gradient_window(obj, c):
    """d/dr of the object view at c, from the gradient of the whole object."""
    dO = fs.object_gradient(obj, 1.0, method='fourier')
    return np.array([_object_window(dO[0], c), _object_window(dO[1], c)])


class PositionDerivativeTest(unittest.TestCase):

    def setUp(self):
        self.obj, self.probe, self.fw, self.grids = _setup()
        self.dP = fs.probe_gradient(self.probe, 1.0, grids=self.grids, lz=LZ)

    def _psi(self, c, probe=None):
        probe = self.probe if probe is None else probe
        return self.fw(probe * _object_window(self.obj, c))

    def _fd(self, c, a, probe=None, h=1e-4):
        e = np.zeros(2); e[a] = h
        return (np.abs(self._psi(c + e, probe)) ** 2 - np.abs(self._psi(c - e, probe)) ** 2) / (2 * h)

    def _J_object(self, c, probe=None):
        probe = self.probe if probe is None else probe
        psi = self._psi(c, probe)
        dO = _object_gradient_window(self.obj, c)
        return fs.intensity_jacobian(psi, np.array([self.fw(probe * dO[0]), self.fw(probe * dO[1])]))

    def _J_probe(self, c, dP):
        O = _object_window(self.obj, c)
        psi = self.fw(self.probe * O)
        return fs.intensity_jacobian(psi, -np.array([self.fw(dP[0] * O), self.fw(dP[1] * O)]))

    def test_J_object_gradient(self):
        c = np.array([1.3, -2.7])
        J = self._J_object(c)
        for a in range(2):
            fd = self._fd(c, a)
            err = np.abs(J[a] - fd).max() / np.abs(fd).max()
            self.assertLess(err, 1e-5, 'axis %d relative error %.2e' % (a, err))

    def test_J_probe_gradient(self):
        c = np.array([1.3, -2.7])
        J = self._J_probe(c, self.dP)
        for a in range(2):
            fd = self._fd(c, a)
            err = np.abs(J[a] - fd).max() / np.abs(fd).max()
            self.assertLess(err, 1e-5, 'axis %d relative error %.2e' % (a, err))

    def test_J_probe_gradient_needs_curvature_term(self):
        c = np.array([0.4, 0.9])
        J = self._J_probe(c, fs.probe_gradient(self.probe, 1.0))
        fd = self._fd(c, 0)
        self.assertGreater(np.abs(J[0] - fd).max() / np.abs(fd).max(), 1e-3)

    def test_J_object_gradient_with_wide_probe(self):
        # A probe that does not vanish at the window edge breaks the probe
        # gradient route but not the object gradient route.
        x = np.arange(N) - N / 2
        X, Y = np.meshgrid(x, x, indexing='ij')
        wide = np.exp(-(X ** 2 + Y ** 2) / (2 * 12.0 ** 2)) * np.exp(0.05j * X ** 2)
        c = np.array([0.7, 1.1])
        fd = self._fd(c, 1, wide)
        J = self._J_object(c, wide)
        self.assertLess(np.abs(J[1] - fd).max() / np.abs(fd).max(), 1e-5)
        O = _object_window(self.obj, c)
        dP = fs.probe_gradient(wide, 1.0, grids=self.grids, lz=LZ)
        Jp = fs.intensity_jacobian(self.fw(wide * O), -np.array([self.fw(dP[0] * O), self.fw(dP[1] * O)]))
        self.assertGreater(np.abs(Jp[1] - fd).max() / np.abs(fd).max(), 1e-2)


class LossGradientTest(unittest.TestCase):
    """Node gradients and control-point gradients of the full fly-scan loss."""

    def setUp(self):
        self.obj, self.probe, self.fw, self.grids = _setup(1)
        rng = np.random.default_rng(5)
        # trajectory in px over time, 3 frames with 2, 3 and 4 nodes
        t = np.linspace(0, 6, 40)
        s = np.stack([4 * np.sin(0.5 * t), 3 * t - 9], 1)
        self.traj = fs.Trajectory.fit(t, s, dtau=1.5)
        self.frame_times = np.array([0.5, 2.5, 4.5])
        self.K = np.array([2, 3, 4])
        self.times, self.fidx, _ = fs.node_times(self.frame_times, 1.0, self.K)
        self.B = self.traj.basis(self.times)
        # synthetic measurement: model at a perturbed trajectory, plus noise
        c_meas = self.traj.control_points + 0.3 * rng.normal(size=self.traj.control_points.shape)
        Imeas = self._intensities(self.B @ c_meas)
        self.Imeas = [rng.poisson(np.maximum(I, 0)).astype(float) for I in Imeas]
        self.w = [(rng.uniform(size=I.shape) > 0.1) / (1. + I) for I in self.Imeas]
        self.fic = [1.0, 0.9, 1.15]

    def _intensities(self, s):
        out = []
        for j in range(len(self.K)):
            nodes = np.nonzero(self.fidx == j)[0]
            out.append(sum(np.abs(self.fw(self.probe * _object_window(self.obj, s[n]))) ** 2 for n in nodes))
        return out

    def _loss(self, s, ML_type):
        L = 0.
        for j, Imodel in enumerate(self._intensities(s)):
            I, w, f = self.Imeas[j], self.w[j], self.fic[j]
            if ML_type == 'gaussian':
                L += (w * (f * Imodel - I) ** 2).sum()
            else:
                Im = f * Imodel + 1e-6
                L += (w * (Im - I * np.log(Im))).sum()
        return L

    def _node_grads(self, s, ML_type):
        Imodel = self._intensities(s)
        g = np.zeros((len(s), 2))
        H = np.zeros((len(s), 2, 2))
        for n, c in enumerate(s):
            j = self.fidx[n]
            psi = self.fw(self.probe * _object_window(self.obj, c))
            dO = _object_gradient_window(self.obj, c)
            J = fs.intensity_jacobian(psi, np.array([self.fw(self.probe * dO[0]), self.fw(self.probe * dO[1])]))
            R, C = fs.loss_weights(ML_type, Imodel[j], self.Imeas[j], self.w[j], self.fic[j])
            g[n], H[n] = fs.node_terms(J, R, C)
        return g, H

    def _check_node_gradient(self, ML_type):
        s = self.B @ self.traj.control_points
        g, H = self._node_grads(s, ML_type)
        h = 1e-4
        for n in (0, 3, 8):
            for a in range(2):
                e = np.zeros_like(s); e[n, a] = h
                fd = (self._loss(s + e, ML_type) - self._loss(s - e, ML_type)) / (2 * h)
                self.assertLess(abs(g[n, a] - fd) / (abs(fd) + 1e-12), 1e-5,
                                '%s node %d axis %d: %g vs %g' % (ML_type, n, a, g[n, a], fd))
        # curvatures are symmetric positive semi-definite
        np.testing.assert_allclose(H, H.transpose(0, 2, 1), rtol=1e-12)
        self.assertTrue((np.linalg.eigvalsh(H) > -1e-9 * np.abs(H).max()).all())

    def test_node_gradient_gaussian(self):
        self._check_node_gradient('gaussian')

    def test_node_gradient_poisson(self):
        self._check_node_gradient('poisson')

    def test_control_point_gradient(self):
        c = self.traj.control_points
        g, H = self._node_grads(self.B @ c, 'gaussian')
        g_c, _ = fs.TrajectorySolver(self.B, c).assemble(g, H)
        g_c = g_c.reshape(c.shape)
        h = 1e-4
        for m in range(c.shape[0]):
            for a in range(2):
                e = np.zeros_like(c); e[m, a] = h
                fd = (self._loss(self.B @ (c + e), 'gaussian') - self._loss(self.B @ (c - e), 'gaussian')) / (2 * h)
                self.assertLess(abs(g_c[m, a] - fd) / (np.abs(g_c).max()), 1e-5)

    def test_gauss_newton_step_decreases_loss(self):
        c = self.traj.control_points
        s = self.B @ c
        g, H = self._node_grads(s, 'gaussian')
        solver = fs.TrajectorySolver(self.B, c, damping=1e-2, max_step=0.5)
        dc, info = solver.step(c, g, H)
        step, loss = solver.backtrack(c, dc, lambda cc: self._loss(self.B @ cc, 'gaussian'))
        self.assertLess(loss, self._loss(s, 'gaussian'))


if __name__ == '__main__':
    unittest.main()
