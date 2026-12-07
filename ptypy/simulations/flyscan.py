# -*- coding: utf-8 -*-
"""
Fly-scan data simulator.

:py:class:`FlyScanSim` produces far-field data of a snake raster recorded on
the fly: every frame is the incoherent sum of many sub-step intensities along
the true trajectory during the exposure, with Poisson noise. The positions
handed to ptypy are the commanded (encoder) positions, while the true
trajectory may carry trigger latency, servo lag and a sinusoidal wobble.

This file is part of the PTYPY package.

    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
"""
import numpy as np

from .. import utils as u
from .. import resources
from .. import defaults_tree
from ..core import geometry
from ..core.data import PtyScan
from ..utils.verbose import logger

__all__ = ['FlyScanSim', 'SnakeTrajectory']


class SnakeTrajectory(object):
    """
    Commanded snake raster: lines along axis 1 at constant speed, joined by
    turnarounds that are cubic Hermite curves in time (continuous position
    and velocity). Lines advance along axis 0.

    All lengths in metres, times in seconds.
    """

    def __init__(self, lines, line_length, line_spacing, velocity, turnaround_time):
        self.lines = int(lines)
        self.line_length = float(line_length)
        self.line_spacing = float(line_spacing)
        self.v = float(velocity)
        self.line_time = self.line_length / self.v
        self.turn_time = float(turnaround_time)
        self.duration = self.lines * self.line_time + (self.lines - 1) * self.turn_time

    def _split(self, t):
        t = np.asarray(t, dtype=np.float64)
        period = self.line_time + self.turn_time
        n = np.clip(np.floor(t / period).astype(int), 0, self.lines - 1)
        tau = t - n * period
        return n, tau

    def _evaluate(self, t, deriv):
        n, tau = self._split(t)
        out = np.zeros(np.shape(t) + (2,))
        sign = np.where(n % 2 == 0, 1.0, -1.0)
        on_line = (tau <= self.line_time) | (n == self.lines - 1)
        # lines (also extrapolates linearly past the ends)
        x0 = np.where(sign > 0, 0.0, self.line_length)
        if deriv == 0:
            out[..., 0] = np.where(on_line, n * self.line_spacing, 0)
            out[..., 1] = np.where(on_line, x0 + sign * self.v * tau, 0)
        else:
            out[..., 1] = np.where(on_line, sign * self.v, 0)
        # turnarounds: Hermite from (y_n, x_end, v_x = sign*v) to (y_n+dy, x_end, -sign*v)
        T = self.turn_time
        s = np.clip((tau - self.line_time) / T, 0, 1) if T > 0 else np.zeros_like(tau)
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        d00, d10, d01, d11 = 6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s
        x_end = np.where(sign > 0, self.line_length, 0.0)
        vx = sign * self.v
        if deriv == 0:
            ty = n * self.line_spacing + h01 * self.line_spacing
            tx = x_end + T * (h10 * vx - h11 * vx)
        else:
            ty = d01 * self.line_spacing / T if T > 0 else 0 * s
            tx = (d10 * vx - d11 * vx)
        out[..., 0] = np.where(on_line, out[..., 0], ty)
        out[..., 1] = np.where(on_line, out[..., 1], tx)
        return out

    def __call__(self, t):
        return self._evaluate(t, 0)

    def velocity(self, t):
        return self._evaluate(t, 1)


@defaults_tree.parse_doc('scandata.FlyScanSim')
class FlyScanSim(PtyScan):
    """
    Simulated fly-scan (snake raster) with a known true trajectory.

    Defaults:

    [name]
    default = FlyScanSim
    type = str
    help =
    doc =

    [shape]
    type = int, tuple
    default = 64
    help = Shape of the diffraction frames

    [lines]
    default = 6
    type = int
    help = Number of scan lines
    lowlim = 1

    [line_length]
    default = 2.0
    type = float
    help = Line length in units of the frame width (shape * resolution)
    lowlim = 0

    [line_spacing]
    default = 0.2
    type = float
    help = Line spacing in units of the frame width
    lowlim = 0

    [step]
    default = 0.15
    type = float
    help = Distance travelled per frame period, in units of the frame width
    lowlim = 0

    [frame_period]
    default = 1.0
    type = float
    help = Trigger period [s]
    lowlim = 0

    [exposure_time]
    default = 0.9
    type = float
    help = Exposure time per frame [s]
    lowlim = 0

    [turnaround_time]
    default = 3.0
    type = float
    help = Duration of each turnaround [s]
    lowlim = 0

    [record_turnarounds]
    default = True
    type = bool
    help = Keep triggering frames during turnarounds
    doc = If False, frames are only recorded on the lines and the frame times
       are irregular. Pass ``FlyScanSim.frame_times`` to the scan model then.

    [probe_fraction]
    default = 0.25
    type = float
    help = Pupil radius as a fraction of the Nyquist frequency
    doc = The probe is a defocused, pupil-limited spot, so its resolution is
       ``resolution / probe_fraction``.

    [probe_size]
    default = 0.5
    type = float
    help = Diameter of the defocused probe in units of the frame width
    doc = Sets the defocus so the probe fits inside its window.
    lowlim = 0

    [defocus]
    default = None
    type = float, None
    help = Defocus phase at the pupil edge [waves]
    doc = None derives it from ``probe_size``: a quadratic pupil phase of ``W`` waves
       spreads the rays over a diameter of ``4 W / q_max`` pixels.

    [photons]
    default = 1e8
    type = float
    help = Photons per frame (integrated over the exposure)

    [add_poisson_noise]
    default = True
    type = bool
    help = Add Poisson noise

    [substeps]
    default = None
    type = int, None
    help = Sub-steps per exposure for the simulation
    doc = None means ``4*K + 1`` with ``K`` the node count the model would choose.

    [latency]
    default = 0.0
    type = float
    help = Trigger latency [s]: the true motion lags the commanded one by this time

    [servo_lag]
    default = 0.0
    type = float
    help = Servo lag kappa [s]: true position = commanded + kappa * commanded velocity

    [wobble_amplitude]
    default = 0.0
    type = float, tuple, list
    help = Amplitude of a sinusoidal wobble [m], scalar (axis 0) or (2,)

    [wobble_period]
    default = 5.0
    type = float
    help = Period of the wobble [s]

    [seed]
    default = 0
    type = int
    help = Seed for the Poisson noise
    """

    def __init__(self, pars=None, **kwargs):
        p = self.DEFAULT.copy(depth=99)
        p.update(pars)
        super(FlyScanSim, self).__init__(p, **kwargs)
        self.p = p

        geo = geometry.Geo(pars=self.meta)
        self.geo = geo
        res = np.asarray(geo.resolution, dtype=np.float64)
        width = float(np.max(res * geo.shape))

        v = p.step * width / p.frame_period
        self.snake = SnakeTrajectory(p.lines, p.line_length * width, p.line_spacing * width,
                                     v, p.turnaround_time)
        if p.record_turnarounds:
            n = int(np.floor((self.snake.duration - p.exposure_time) / p.frame_period)) + 1
            self.frame_times = np.arange(n) * p.frame_period
        else:
            per_line = int(np.floor((self.snake.line_time - p.exposure_time) / p.frame_period)) + 1
            period = self.snake.line_time + self.snake.turn_time
            self.frame_times = np.concatenate(
                [l * period + np.arange(per_line) * p.frame_period for l in range(p.lines)])
        self.num_frames = len(self.frame_times)
        self.exposure_time = p.exposure_time

        # Probe: defocused pupil-limited spot
        sh = tuple(geo.shape)
        q0 = np.fft.fftfreq(sh[0])[:, None]
        q1 = np.fft.fftfreq(sh[1])[None, :]
        qmax = 0.5 * p.probe_fraction
        qr = np.sqrt(q0 ** 2 + q1 ** 2) / qmax
        defocus = p.defocus if p.defocus is not None else p.probe_size * min(sh) * qmax / 4.
        pupil = (qr < 1).astype(complex) * np.exp(2j * np.pi * defocus * qr ** 2)
        probe = np.fft.fftshift(np.fft.ifft2(pupil))
        probe *= np.sqrt(p.photons / u.abs2(probe).sum())
        self.pr = probe
        self.delta = float(np.max(res)) / p.probe_fraction

        # Node count of the model and simulation sub-steps
        smear = v * p.exposure_time
        K = max(int(np.ceil(2 * smear / self.delta - 1e-9)), 1)
        self.substeps = p.substeps if p.substeps is not None else 4 * K + 1

        # Object large enough for the true trajectory plus margin
        self.res = res
        t_all = np.linspace(-1, self.snake.duration + 1, 2000)
        r = self.true_trajectory(t_all)
        self.margin = 12
        self.origin = r.min(0)
        extent = np.ceil((r.max(0) - self.origin) / res).astype(int)
        frame = extent + np.array(sh) + 2 * self.margin + 4
        try:
            self.obj = resources.flower_obj(tuple(frame))
        except Exception:
            self.obj = np.exp(1j * u.gf_2d(np.random.default_rng(1).normal(size=frame), 2.))
        self.rng = np.random.default_rng(p.seed)
        self.load_common_in_parallel = True
        logger.info('FlyScanSim: %d frames, velocity %.3e m/s, smear %.2f delta, %d sub-steps'
                    % (self.num_frames, v, smear / self.delta, self.substeps))

    def commanded_trajectory(self, t):
        return self.snake(t)

    def true_trajectory(self, t):
        p = self.p
        t = np.asarray(t, dtype=np.float64)
        tl = t - p.latency
        r = self.snake(tl) + p.servo_lag * self.snake.velocity(tl)
        amp = np.broadcast_to(np.asarray(p.wobble_amplitude, dtype=np.float64), (2,)) \
            if np.ndim(p.wobble_amplitude) else np.array([p.wobble_amplitude, 0.0])
        if np.any(amp != 0):
            r = r + np.sin(2 * np.pi * t / p.wobble_period)[..., None] * amp
        return r

    def load_positions(self):
        # encoder reading at mid-exposure (flyscan.position_time = 0.5)
        return self.commanded_trajectory(self.frame_times + 0.5 * self.exposure_time)

    def load_weight(self):
        return np.ones(self.pr.shape)

    def _sub_intensity(self, pos):
        """Far-field intensity at a continuous true position (exact sub-pixel shift)."""
        sh = np.array(self.pr.shape)
        pix = (pos - self.origin) / self.res + self.margin + 2
        ip = np.floor(pix).astype(int)
        frac = pix - ip
        m = self.margin
        win = self.obj[ip[0] - m:ip[0] + sh[0] + m, ip[1] - m:ip[1] + sh[1] + m]
        q0 = np.fft.fftfreq(win.shape[0])[:, None]
        q1 = np.fft.fftfreq(win.shape[1])[None, :]
        win = np.fft.ifft2(np.fft.fft2(win) * np.exp(2j * np.pi * (q0 * frac[0] + q1 * frac[1])))
        o = win[m:m + sh[0], m:m + sh[1]]
        return u.abs2(self.geo.propagator.fw(self.pr * o))

    def load(self, indices):
        raw = {}
        n = self.substeps
        alpha = (np.arange(n) + 0.5) / n
        for k in indices:
            t = self.frame_times[k] + self.exposure_time * alpha
            r = self.true_trajectory(t)
            I = sum(self._sub_intensity(rr) for rr in r) / n
            if self.p.add_poisson_noise:
                raw[k] = self.rng.poisson(I).astype(np.int32)
            else:
                raw[k] = I
        return raw, {}, {}
