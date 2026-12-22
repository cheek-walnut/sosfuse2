"""Rays, endpoint columns and packed output of single grid cells.

Worker processes import this module without the solver or the resident geometry classes.
"""

import json
import time

import numpy as np

from ..atmosphere.components import MOLECULAR_COLUMNS
from ..backends import numpy_reference
from ..backends.flags import GROUND_FLUX, MOMENTS
from ..foundation.harmonics import polarized_modes
from ..foundation.timers import stage
from ..foundation.top import Domain
from ..precompute.packed_cache import SerialPackedCache
from ..rays.shell_segments import incoming_rays
from .geometry_workers import worker_event
from .ray_bundle import Bundle


def pack(p, d, n, s, scope, weights=None, ground=True):
    p = np.broadcast_to(p, d.shape).copy()
    d = np.ascontiguousarray(d, 'f8')
    old = scope.b.sh.old
    edges = old.probe.boundaries(p, d)
    end = edges[:, -1]
    dot = np.sum(p * d, -1)
    pp = np.sum(p * p, -1)
    more = []
    for height in getattr(old, 'domain', Domain()).extra_shells:
        disc = dot * dot - pp + (6371.0 + height) ** 2
        for sign in (-1, 1):
            rr = -dot + sign * np.sqrt(np.maximum(disc, 0))
            more.append(np.where((disc > 0) & (rr > 0) & (rr < end), rr, end))
    edges = np.sort(np.column_stack([edges, *more]), axis=-1)
    qa = p[:, None, :] + edges[:, :-1, None] * d[:, None, :]
    qb = p[:, None, :] + edges[:, 1:, None] * d[:, None, :]
    lower = np.sum(qa * qa, axis=-1) <= np.sum(qb * qb, axis=-1)
    B = scope.basis_at(p)
    qe = p + end[:, None] * d
    re = np.linalg.norm(qe, axis=-1)
    ch = np.arccos(np.clip(qe[:, 2] / re, -1, 1))
    j = np.clip(np.searchsorted(s.geo.chi, ch, side='right') - 1, 0, len(s.geo.chi) - 2)
    f = np.clip((ch - s.geo.chi[j]) / (s.geo.chi[j + 1] - s.geo.chi[j]), 0, 1)
    joint = {}
    if ground:
        from ..rays.ray_columns import integrate, replace

        optics = getattr(s, 'density_optics', None)
        profile = getattr(s, 'strato', {}).get('profile')
        col, corrected, strato = integrate(
            p, d, old, 24, legacy=True, optics=optics, profile=profile, edges=edges, main=True
        )
        # Numerically equivalent to old.total_columns(p,d,24) at rtol 1e-3, plus independent sidecars.
        if optics is not None:
            joint['density'] = replace(col, corrected, optics)[:, MOLECULAR_COLUMNS].astype('f4')
        if strato is not None:
            joint['strato'] = strato.astype('f4')
    else:
        col = np.zeros((len(d), 5), 'f8')
    return dict(
        p=p,
        d=d,
        edges=edges,
        lower=lower,
        target=B,
        dloc=np.einsum('nij,ni->nj', B, d),
        weight=np.ones(len(d), 'f8') if weights is None else weights,
        end_index=j.astype('i4'),
        end_fraction=f,
        end_columns=col,
        hits_ground=re < 6371.0 + 1e-5,
        nq=n,
        **({'curved_view': True} if not ground and getattr(s, 'observer_refraction', False) else {}),
        **({'_joint': joint} if joint else {}),
    )


class TransientGeometry:
    """Small reference/selftest geometry; never enables a full production cache."""

    def __init__(self, s, scope):
        self.s = s
        self.scope = scope
        self.groups = {}
        self.bundle = None
        self.ground_bundle = None
        self.stats = dict(cells=0, rays=0, samples=0, compact_bytes=0, scope='transient reduced validation geometry')

    def cell(self, cell):
        if cell not in self.groups:
            with stage('geometry_cell_build'):
                s = self.s
                b = self.scope.b
                ih, ic = divmod(cell, len(s.geo.chi))
                r = 6371.0 + s.geo.h[ih]
                ch = s.geo.chi[ic]
                loc, w = b.legacy.incoming(r, ch, s.geo.cfg['nmu'], s.geo.cfg['nphi'], 4.0, True)
                p, d = incoming_rays(b.sh.old.probe.frame, r, ch, loc)
                g = pack(p, d, s.geo.cfg['path_n'], s, self.scope, w)
                self.groups[cell] = g
                self.stats['cells'] += 1
                self.stats['rays'] += len(d)
                self.stats['samples'] += int((np.diff(g['edges'], axis=1) > 1e-8).sum()) * g['nq']
        return self.groups[cell]

    def evaluate(self, s, field, first=False, phase=MOMENTS, ground_only=False, boundary=None, timed=False):
        xp = s.kernel.xp
        count = len(s.geo.chi) if ground_only else s.geo.ns
        if xp is not np:
            attr = 'ground_bundle' if ground_only else 'bundle'
            bundle = getattr(self, attr)
            if bundle is None:
                bundle = Bundle(
                    [self.cell(i) for i in range(count)], xp, refraction=hasattr(s, 'solar_beams'),
                    geometry_workers=s.ctx.preparation.geometry_workers,
                )
                setattr(self, attr, bundle)
                self.stats['compact_bytes'] = max(self.stats['compact_bytes'], bundle.bytes)
            moment, flux, _ = s.kernel.launch(bundle, s, field, first, phase, boundary, timed)
            return moment, flux
        from ..backends import mlx_backend

        if s.kernel.mlx.enabled:
            result = mlx_backend.evaluate(self, s, field, first, phase, ground_only, boundary, mlx=s.kernel.mlx)
            if result is not None:
                return result
        moments = np.zeros((count, 4 + s.kernel.K + polarized_modes(s), s.W), 'f8')
        flux = np.empty((count, s.W), 'f8')
        for i in range(count):
            g = self.cell(i)
            c = s.kernel.setup(s, g['nq'])
            with stage('launch_first' if first else 'launch_ground' if phase == GROUND_FLUX else 'launch_warm'):
                value, Y = numpy_reference.transport(g, c, field, first, boundary, s.kernel.metrics, return_basis=True)
                moments[i], flux[i] = numpy_reference.project(g, value, c, Y, ground_only=phase == GROUND_FLUX)
        return moments, flux


class EndpointCells(TransientGeometry):
    """Read v1 cells or compute their arrays. No output directory or device is needed by workers."""

    def __init__(self, s, scope, legacy):
        super().__init__(s, scope)
        self.legacy = legacy
        self._joint_cells = {}
        self.stats['legacy_cells_read'] = 0

    def cached_cell(self, i):
        """Original v1 cell: read from the legacy folder if complete, else generate (not stored)."""
        folder = self.legacy / f'cell_{i:05d}'
        marker = folder / 'complete.json'
        if marker.exists():
            with stage('geometry_legacy_read'):
                meta = json.loads(marker.read_text())
                arrays = {
                    name: np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False) for name in meta['keys']
                }
            self.stats['legacy_cells_read'] += 1
            return arrays, meta
        g = self.cell(i)
        bundle = Bundle([g], np)
        self._joint_cells[i] = g.get('_joint', {})
        meta = dict(
            keys=list(bundle.arrays),
            rays=bundle.rays,
            edges=len(bundle.arrays['edges']),
            bytes=bundle.bytes,
            samples=int((np.diff(g['edges'], axis=1) > 1e-8).sum()) * g['nq'],
            nq=bundle.nq,
        )
        self.groups.clear()
        return bundle.arrays, meta


class PackedCache(SerialPackedCache):
    """A packed writer with a worker setting bound to this cache instance."""

    def __init__(self, folder, *, workers):
        super().__init__(folder)
        self._workers = workers

    def build(self, ncell, cell_arrays, progress=None):
        """Let a resident geometry distribute its own cells. Any other callback is written serially."""
        started = time.perf_counter()
        write_cells = getattr(getattr(cell_arrays, '__self__', None), 'write_cells', None)
        if write_cells is None or getattr(cell_arrays, '__func__', None) is not EndpointCells.cached_cell:
            worker_event('fallback', 1, 0, 'callback is not ResidentGeometry.cached_cell', started)
            return super().build(ncell, cell_arrays, progress)
        return write_cells(super().build, self._workers, ncell, progress)
