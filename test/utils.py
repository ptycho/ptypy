"""\
Utility functions and classes to support MPI computing.

This file is part of the PTYPY package.
    module:: utils
.. moduleauthor:: Aaron Parsons <scientificsoftware@diamond.ac.uk>
    :copyright: Copyright 2014 by the PTYPY team, see AUTHORS.
    :license: see LICENSE for details.
    :platform: Unix
    :synopsis: utilities for the test framework
"""
import inspect
import shutil
import os
import tempfile
import numpy as np
from ptypy import utils as u
from ptypy.core import Ptycho
from ptypy.utils import parallel


def get_test_data_path(name):
    path = inspect.stack()[0][1]
    return '/'.join(os.path.split(path)[0].split(os.sep)[:-2] +
                    ['test_data/', name,'/'])


def PtyscanTestRunner(ptyscan_instance, data_params, save_type='append', auto_frames=20, ncalls=1, cleanup=True):
        u.verbose.set_level(3)
        out_dict = {}
        outdir = tempfile.mkdtemp()
        data_params.dfile = '%s/prep.h5' % outdir
        out_dict['output_file'] = data_params.dfile
        data_params.save = save_type
        a = ptyscan_instance(data_params)
        a.initialize()
        out_dict['msgs'] = []
        i=0
        while i<ncalls:
            out_dict['msgs'].append(a.auto(auto_frames))
            i+=1
        if cleanup:
            shutil.rmtree(outdir)
        return out_dict


def EngineTestRunner(engine_params,propagator='farfield',output_path='./', output_file=None,
                    autosave=True, scanmodel="Full", verbose_level="info", init_correct_probe=False,
                    frames_per_block=100000):

    p = u.Param()
    p.frames_per_block = frames_per_block
    p.verbose_level = verbose_level
    p.io = u.Param()
    p.io.home = output_path
    p.io.rfile = "%s.ptyr" % output_file
    p.io.interaction = u.Param()
    p.io.interaction.active = False
    p.io.autosave = u.Param(active=autosave)
    p.io.autoplot = u.Param(active=False)
    p.scans = u.Param()
    p.scans.MF = u.Param()
    p.scans.MF.name = scanmodel
    p.scans.MF.propagation = propagator
    p.scans.MF.data = u.Param()
    p.scans.MF.data.name = 'MoonFlowerScan'
    p.scans.MF.data.num_frames = 200
    p.scans.MF.data.shape = 64
    p.scans.MF.data.save = None
    p.scans.MF.data.photons = 1e8
    p.scans.MF.data.psf = 0.0
    p.scans.MF.data.density = 0.2
    p.scans.MF.data.add_poisson_noise = False
    p.scans.MF.coherence = u.Param()
    p.scans.MF.coherence.num_probe_modes = 1
    p.engines = u.Param()
    p.engines.engine00 = engine_params
    P = Ptycho(p, level=4)
    if init_correct_probe:
        P.probe.S['SMFG00'].data[0] = P.model.scans['MF'].ptyscan.pr
    P.run()

    # important for subdividing data, ensure a fresh start if a test will be
    # run afterwards
    parallel.loadmanager.reset()

    return P


def EngineTestRunner2(engine_params,propagator='farfield',output_path='./', output_file=None,
                    autosave=True, scanmodel="Full", verbose_level="info", init_correct_probe=False):

    p = u.Param()
    p.verbose_level = verbose_level
    p.io = u.Param()
    p.io.home = output_path
    p.io.rfile = "%s.ptyr" % output_file
    p.io.interaction = u.Param()
    p.io.interaction.active = False
    p.io.autosave = u.Param(active=autosave)
    p.io.autoplot = u.Param(active=False)

    # Simulation parameters
    sim = u.Param()
    sim.energy = 17.0
    sim.distance = 2.886
    sim.psize = 51e-6
    sim.shape = 128
    sim.xy = u.Param()
    sim.xy.model = "round"
    sim.xy.spacing = 250e-9
    sim.xy.steps = 30
    sim.xy.extent = 4e-6

    sim.illumination = u.Param()
    sim.illumination.model = None
    sim.illumination.photons = 3e8
    sim.illumination.aperture = u.Param()
    sim.illumination.aperture.diffuser = None
    sim.illumination.aperture.form = "rect"
    sim.illumination.aperture.size = 35e-6
    sim.illumination.aperture.central_stop = None
    sim.illumination.propagation = u.Param()
    sim.illumination.propagation.focussed = 0.08
    sim.illumination.propagation.parallel = 0.0014
    sim.illumination.propagation.spot_size = None

    sim.sample = u.Param()
    sim.sample.model = u.xradia_star((1000,1000),minfeature=3,contrast=0.0)
    sim.sample.process = u.Param()
    sim.sample.process.offset = (100,100)
    sim.sample.process.zoom = 1.0
    sim.sample.process.formula = "Au"
    sim.sample.process.density = 19.3
    sim.sample.process.thickness = 2000e-9
    sim.sample.process.ref_index = None
    sim.sample.process.smoothing = None
    sim.sample.fill = 1.0+0.j

    sim.detector = 'GenericCCD32bit'
    sim.verbose_level = 1
    sim.psf = 1. # emulates partial coherence
    sim.plot = False

    # Scan model and initial value parameters
    p.scans = u.Param()
    p.scans.scan00 = u.Param()
    p.scans.scan00.name = scanmodel
    p.scans.scan00.coherence = u.Param()
    p.scans.scan00.coherence.num_probe_modes = 1
    p.scans.scan00.coherence.num_object_modes = 1
    p.scans.scan00.sample = u.Param()
    p.scans.scan00.sample.model = 'stxm'
    p.scans.scan00.sample.process =  None
    p.scans.scan00.propagation = propagator

    # (copy the simulation illumination and change specific things)
    p.scans.scan00.illumination = sim.illumination.copy(99)
    if not init_correct_probe:
        p.scans.scan00.illumination.aperture.form = 'circ'
        p.scans.scan00.illumination.propagation.focussed = 0.06
        p.scans.scan00.illumination.diversity = u.Param()
        p.scans.scan00.illumination.diversity.power = 0.1
        p.scans.scan00.illumination.diversity.noise = (np.pi,3.0)

    # Scan data (simulation) parameters
    p.scans.scan00.data = u.Param()
    p.scans.scan00.data.name = 'SimScan'
    p.scans.scan00.data.update(sim)
    p.scans.scan00.data.save = None
    p.engines = u.Param()
    p.engines.engine00 = engine_params
    P = Ptycho(p, level=4)
    P.run()

    # important for subdividing data, ensure a fresh start if a test will be
    # run afterwards
    parallel.loadmanager.reset()

    return P

def seeded_view_order(seed):
    """
    Context manager that gives the stochastic engines a seeded view order.

    They draw their view order from an unseeded ``numpy.random.default_rng()``;
    patching it lets two reconstructions see the views in the same order, so
    their results can be compared without the draw entering the comparison.
    """
    from unittest import mock
    return mock.patch("numpy.random.default_rng",
                      lambda *a, **k: np.random.Generator(np.random.PCG64(seed)))


def ncorr(a, b):
    """Phase and scale invariant normalised correlation of two complex fields."""
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.abs(np.vdot(a, b)) / den) if den else 0.0


def register_shift(a, b):
    """Integer shift that best aligns ``b`` onto ``a``, by cross-correlation."""
    A = np.fft.fft2(a - a.mean())
    B = np.fft.fft2(b - b.mean())
    cc = np.fft.ifft2(A * np.conj(B))
    idx = np.unravel_index(np.argmax(np.abs(cc)), cc.shape)
    return [int(s) if s <= n // 2 else int(s - n) for s, n in zip(idx, cc.shape)]


def common_central(a, b, frac=0.75):
    """The same central fraction of both arrays, for a like-for-like compare."""
    n0 = int(min(a.shape[-2], b.shape[-2]) * frac)
    n1 = int(min(a.shape[-1], b.shape[-1]) * frac)

    def crop(x):
        c0 = (x.shape[-2] - n0) // 2
        c1 = (x.shape[-1] - n1) // 2
        return x[..., c0:c0 + n0, c1:c1 + n1]
    return crop(a), crop(b)


def aligned_ncorr(a, b, margin_frac=0.1, crop_frac=0.75):
    """
    ``ncorr`` after removing the joint-translation gauge.

    A ptychographic solution is only defined up to a common shift of probe and
    object, so two engines may land on different shifts of the same solution.
    The fields are registered against each other before the correlation is
    taken, and the wrap-around margins are trimmed.
    """
    a, b = common_central(a, b, frac=crop_frac)
    b = np.roll(b, register_shift(a, b), axis=(-2, -1))
    m = max(1, int(min(a.shape[-2:]) * margin_frac))
    return ncorr(a[..., m:-m, m:-m], b[..., m:-m, m:-m])


def FlyScanParams(engine_params, scanmodel="FlyScanFull", frames_per_block=100000, output_path='./',
                  verbose_level="critical", sim=None, flyscan=None, num_probe_modes=1):
    """
    Parameters for a small simulated fly scan (FlyScanSim) reconstructed with
    a fly-scan model. ``sim`` and ``flyscan`` update the simulator and the
    model's ``flyscan`` subtree.
    """
    p = u.Param()
    p.frames_per_block = frames_per_block
    p.verbose_level = verbose_level
    p.io = u.Param()
    p.io.home = output_path
    p.io.rfile = None
    p.io.interaction = u.Param(active=False)
    p.io.autosave = u.Param(active=False)
    p.io.autoplot = u.Param(active=False)
    p.scans = u.Param()
    p.scans.FS = u.Param()
    p.scans.FS.name = scanmodel
    p.scans.FS.data = u.Param(name='FlyScanSim', shape=32, lines=3, line_length=1.5,
                              line_spacing=0.25, step=0.15, frame_period=1.0, exposure_time=0.9,
                              turnaround_time=2.0, psize=172e-6, distance=7.0, energy=6.2,
                              photons=1e7, save=None)
    if sim is not None:
        p.scans.FS.data.update(sim)
    p.scans.FS.coherence = u.Param(num_probe_modes=num_probe_modes)
    p.scans.FS.flyscan = u.Param(exposure_time=p.scans.FS.data.exposure_time,
                                 frame_period=p.scans.FS.data.frame_period, knot_spacing=1.0)
    if flyscan is not None:
        p.scans.FS.flyscan.update(flyscan)
    p.engines = u.Param()
    p.engines.engine00 = engine_params
    return p
