"""Solver, ray packing and cell construction of the CPU reference engine; state is read from the engine context."""

from collections.abc import Callable
from dataclasses import dataclass
import time

import numpy as np

from ..atmosphere.ground import reflected_sun, set_ground, unpolarized_tensor
from ..foundation.harmonics import mode_indices
from ..rays.shell_segments import incoming_rays


def basis_at(q):
    r = np.linalg.norm(q, axis=-1)
    up = q / r[..., None]
    cos = up[..., 2]
    ex = np.array([0.0, 0.0, 1.0]) - cos[..., None] * up
    length = np.linalg.norm(ex, axis=-1)
    ex = np.divide(ex, length[..., None], out=np.zeros_like(ex), where=length[..., None] > 1e-12)
    ex = np.where(
        (length < 1e-12)[..., None],
        np.stack([-np.where(cos >= 0, 1.0, -1.0), np.zeros_like(cos), np.zeros_like(cos)], -1),
        ex,
    )
    return np.stack([ex, np.cross(up, ex), up], -1)


def pack(ctx, p, d, h, ch, sun, n):
    rows = []
    pts = []
    bases = []
    lits = []
    for active, q, r, ds, prefix in ctx.b.sh.old.geometry_segments(p, d, n):
        base, ah, ac, mu, cp = ctx.b.sh.spatial_lookup(q, r, d[active, None, :], h, ch)
        sc, lit = sun.lookup(q, r)
        rho = np.linalg.norm(q[..., :2], axis=-1)
        cx = np.divide(q[..., 0], rho, out=np.ones_like(rho), where=rho > 1e-12)
        sx = np.divide(q[..., 1], rho, out=np.zeros_like(rho), where=rho > 1e-12)
        z = np.stack(
            [
                ah,
                ac,
                mu,
                cp,
                ds,
                r - ctx.b.R,
                *[prefix[..., k] for k in range(5)],
                *[sc[..., k] for k in range(5)],
                cx,
                sx,
            ],
            -1,
        )
        rows.append(np.repeat(active, ds.shape[1]))
        pts.append(z.reshape(-1, 18).astype('f4'))
        bases.append(base.ravel())
        lits.append(lit.ravel())
    B = basis_at(p)
    if not rows:
        return dict(
            off=np.zeros(len(d) + 1, 'i8'),
            base=np.empty(0, 'i4'),
            point=np.empty((0, 18), 'f4'),
            lit=np.empty(0, 'u1'),
            nu=d[:, 2].copy(),
            target=np.ascontiguousarray(B),
            dloc=np.einsum('nij,ni->nj', B, d),
        )
    row = np.concatenate(rows)
    order = np.argsort(row, kind='stable')
    return dict(
        off=np.r_[0, np.cumsum(np.bincount(row, minlength=len(d)))].astype('i8'),
        base=np.concatenate(bases)[order].astype('i4'),
        point=np.concatenate(pts)[order],
        lit=np.concatenate(lits)[order].astype('u1'),
        nu=d[:, 2].copy(),
        target=np.ascontiguousarray(B),
        dloc=np.einsum('nij,ni->nj', B, d),
    )


def observer_rays(ctx, sun_elevation, elevation, azimuth):
    """Line of sight in the solver frame. All angles are in degrees."""
    grid = ctx.b
    return _directions(grid.sh.old.probe.frame, grid.R + grid.sh.OBS, sun_elevation, elevation, azimuth)


def _directions(frame, radius, sun_elevation, elevation, azimuth):
    e, z = np.deg2rad(elevation), np.deg2rad(azimuth)
    p, up, ex = frame(np.array(radius), np.deg2rad(90 - sun_elevation))
    ey = np.cross(up, ex)
    directions = np.sin(e)[:, None] * up + np.cos(e)[:, None] * (np.cos(z)[:, None] * ex + np.sin(z)[:, None] * ey)
    return p, directions


@dataclass(slots=True, eq=False)
class Observer:
    """Geometry and spectral weights needed to assemble a table after transport."""

    frame: Callable
    radius: float
    solar: np.ndarray
    W: int
    query_n: int
    export_first_order: bool
    first_order_table: np.ndarray | None = None

    @classmethod
    def from_solver(cls, solver):
        grid = solver.ctx.b
        return cls(
            grid.sh.old.probe.frame,
            grid.R + grid.sh.OBS,
            solver.solar,
            solver.W,
            getattr(solver.geo, 'query_n', 24),
            getattr(solver, 'export_first_order', False),
        )

    def project(self, h, el, az, nodes, pack, evaluate):
        """Reduce both lanes in ray order and apply the solar spectrum once."""
        ee, aa = np.broadcast_arrays(el, az)
        p, directions = _directions(self.frame, self.radius, h, ee.ravel(), aa.ravel())
        out = np.empty((len(directions), self.W, 2))
        for j in range(0, len(directions), 64):
            rays = directions[j : j + 64]
            raw = pack(np.broadcast_to(p, rays.shape), rays, nodes)
            values = evaluate(raw)
            out[j : j + len(rays)] = values[..., :3].sum(-1)
        return out.reshape(*ee.shape, self.W, 2) * self.solar[:, None]

    def query(self, h, el, az, field, first, *, pack, transport):
        """Replay already transported packs without retaining a solver or kernel."""
        return self.project(h, el, az, self.query_n, pack, lambda raw: transport(raw, self, field, first))


class Solver:
    def __init__(self, ctx, g, kernel, wavelengths, mode=0, delta=0.03):
        self.ctx = ctx
        self.geo, self.kernel, self.mode, self.delta = g, kernel, mode, delta
        self.folder = g.folder
        self.wl = np.asarray(wavelengths, float)
        self.W = len(self.wl)
        self.V = 2 * self.W
        self.active = np.ones(self.V, 'i4')
        sh = self.ctx.b.sh
        self.ext = np.ascontiguousarray(sh.old.coefficients(self.wl, sh.NORMAL))
        self.asca = np.ascontiguousarray(self.ext[1] * sh.NORMAL['ssa'])
        self.hr = np.exp(-g.h / 8)
        self.ha = self.ctx.AER_PROFILE(g.h)
        if self.ctx.domain.top_km > self.ctx.domain.lower_end:
            self.ha = np.where(g.h > self.ctx.domain.lower_end, 0, self.ha)
        self.solar = np.interp(self.wl, sh.old.SPEC['wavelength_nm'], sh.old.SPEC['solar'])
        self.levels, _ = mode_indices(32)
        self.rf = (self.levels[:6] == 0) + 0.1 * (self.levels[:6] == 2)
        self.af = self.ctx.AER_G**self.levels
        self.dummy = np.empty(0, 'f4')
        t = time.perf_counter()
        if self.ctx.prepare_ground:
            self.prepare_ground()
        self.prepare_seconds = time.perf_counter() - t
        self.timings = dict(transport_seconds=0.0, projection_seconds=0.0, ground_seconds=0.0)

    def _ground_rows(self):
        """Trace the incoming quadrature from each cell to its sunlit surface points."""
        grid = self.ctx.b
        medium = grid.sh.old
        geo = self.geo
        for cell in range(geo.ns):
            ih, ic = divmod(cell, len(geo.chi))
            radius = grid.R + geo.h[ih]
            chi = geo.chi[ic]
            local, weights = grid.sh.incoming(radius, chi, 1)
            p, d = incoming_rays(medium.probe.frame, radius, chi, local)
            end = medium.probe.boundaries(p, d)[:, -1]
            q = p + end[:, None] * d
            r = np.linalg.norm(q, axis=-1)
            columns = medium.total_columns(p, d, 24)
            solar, lit = geo.sun.lookup(q, np.maximum(grid.R, r))
            zenith = np.arccos(np.clip(q[:, 2] / r, -1, 1))
            transmission = np.exp(-(solar + columns) @ self.ext)
            yield local, reflected_sun(grid.sh.NORMAL['albedo'], zenith, transmission, lit, r < grid.R + 1e-5, weights)

    def prepare_ground(self):
        set_ground(self, self._ground_rows(), coefficient=2 * self.ctx.C)

    def radiance(self, i, field, boundary=None):
        z = self.geo.cell(i, self)
        t = time.perf_counter()
        L = self.kernel.transport(z, self, field) + z['first']
        self.timings['transport_seconds'] += time.perf_counter() - t
        if boundary is not None:
            E = (1 - z['end_fraction'][:, None, None]) * boundary[z['end_index']] + z['end_fraction'][
                :, None, None
            ] * boundary[z['end_index'] + 1]
            P = unpolarized_tensor(z['loc'])
            L += E[..., None] * z['ground_tr'][:, :, None, None] * P[:, None, None, :]
        return z, L

    def boundary(self, field):
        t = time.perf_counter()
        out = np.empty((len(self.geo.chi), self.W, 2))
        for i in range(len(out)):
            z, L = self.radiance(i, field)
            intensity = L[..., :3].sum(-1)
            out[i] = (
                self.ctx.b.sh.NORMAL['albedo']
                / np.pi
                * np.einsum('n,nwl->wl', z['weight'] * np.maximum(0, z['loc'][:, 2]), intensity)
            )
        self.timings['ground_seconds'] += time.perf_counter() - t
        return out

    def apply(self, field):
        boundary = self.boundary(field)
        out = np.empty_like(field)
        t = time.perf_counter()
        last = t
        for i in range(self.geo.ns):
            z, L = self.radiance(i, field, boundary)
            tt = time.perf_counter()
            intensity = L[..., :3].sum(-1)
            ch = self.geo.chi[i % len(self.geo.chi)]
            v = z['loc']
            glob = np.column_stack(
                [v[:, 2] * np.sin(ch) - v[:, 0] * np.cos(ch), -v[:, 1], v[:, 2] * np.cos(ch) + v[:, 0] * np.sin(ch)]
            )
            Y = self.kernel.basis(glob, 32)
            moment = Y.T @ (intensity.reshape(len(intensity), self.V) * z['weight'][:, None])
            matrix = np.einsum('n,nwlp->pwl', z['weight'], L).reshape(4, self.V)
            out[i, :4] = matrix * np.repeat(2 * self.ctx.C * self.ext[0], 2)[None, :]
            out[i, 4:10] = moment[:6] * self.rf[:, None] * np.repeat(self.ext[0], 2)[None, :]
            out[i, 10:] = moment * self.af[:, None] * np.repeat(self.asca, 2)[None, :]
            inactive = self.active == 0
            out[i, :, inactive] = field[i, :, inactive]
            self.timings['projection_seconds'] += time.perf_counter() - tt
            if time.perf_counter() - last > 30:
                print(
                    f'FULL STREAM {self.geo.name} cell={i}/{self.geo.ns} seconds={time.perf_counter() - t:.1f} RSS={self.ctx.b.peak() / 1e9:.3f}GB',
                    flush=True,
                )
                last = time.perf_counter()
        return out

    def query(self, h, el, az, field=None, first=False, n=None, *, pack=None, transport=None):
        """Trace observer directions. Capture and replay can supply per-call ray operations."""
        observer = Observer.from_solver(self)
        field = self.ms if field is None else field
        if pack is None:
            pack = self.geo.pack

        def evaluate(raw):
            operation = self.kernel.transport if transport is None else transport
            return operation(raw, self, field, first)

        active = self.active
        self.active = np.ones_like(active)
        try:
            return observer.project(h, el, az, n or observer.query_n, pack, evaluate)
        finally:
            self.active = active

    def boxes(self, field, first=False, *, pack=None, transport=None):
        """Use a 4 × 4 quadrature for each convergence or diagnostic direction."""
        u, w = np.polynomial.legendre.leggauss(4)
        weights = (w[:, None] * w[None, :] / 4).ravel()
        grid = self.ctx.b
        el = np.array([e + de for _, e, z in grid.DIRS for de in u for dz in u])
        az = np.array([z + dz for _, e, z in grid.DIRS for de in u for dz in u])
        nodes = getattr(self.geo, 'monitor_n', None)
        result = []
        for h in (*grid.HS, *getattr(grid, 'HS_RECORD', ())):
            values = self.query(h, el, az, field, first, nodes, pack=pack, transport=transport)
            shaped = values.reshape(len(grid.DIRS), 16, self.W, 2)
            result.append(np.einsum('dnwl,n->dwl', shaped, weights))
        return np.stack(result)


def build(self, i, s):
    t = time.perf_counter()
    ih, ic = divmod(i, len(self.chi))
    grid = self.ctx.b
    radius = grid.R + self.h[ih]
    loc, w = grid.legacy.incoming(radius, self.chi[ic], self.cfg['nmu'], self.cfg['nphi'], 4.0, True)
    self.meta['solid_angle_max_relative'] = max(self.meta['solid_angle_max_relative'], abs(w.sum() / (4 * np.pi) - 1))
    p, d = incoming_rays(grid.sh.old.probe.frame, radius, self.chi[ic], loc)
    end = grid.sh.old.probe.boundaries(p, d)[:, -1]
    qe = p + end[:, None] * d
    re = np.linalg.norm(qe, axis=-1)
    col = grid.sh.old.total_columns(p, d, 24)
    hits_ground = re < grid.R + 1e-5
    tr = np.exp(-col @ s.ext) * hits_ground[:, None]
    ec = np.arccos(np.clip(qe[:, 2] / re, -1, 1))
    j = np.clip(np.searchsorted(self.chi, ec, side='right') - 1, 0, len(self.chi) - 2)
    frac = np.clip((ec - self.chi[j]) / (self.chi[j + 1] - self.chi[j]), 0, 1)
    self.meta['geometry_seconds'] += time.perf_counter() - t
    chunks = []
    first = []
    off = [0]
    for start in range(0, len(loc), 256):
        t = time.perf_counter()
        z = self.pack(p[start : start + 256], d[start : start + 256], self.cfg['path_n'])
        self.meta['geometry_seconds'] += time.perf_counter() - t
        t = time.perf_counter()
        first.append(s.kernel.transport(z, s, s.dummy, True).astype('f4'))
        self.meta['first_seconds'] += time.perf_counter() - t
        if self.compact:
            t = time.perf_counter()
            q = z['point']
            ds = q[:, 4] * np.exp(-q[:, 6:11].astype(float) @ s.ext[:, 0])
            z['point'] = np.column_stack([q[:, 0], q[:, 1], ds, q[:, 5], q[:, 16], q[:, 17]]).astype('f4')
            self.meta['fold_seconds'] += time.perf_counter() - t
        off.extend((z['off'][1:] + off[-1]).tolist())
        chunks.append(z)
    z = dict(
        off=np.array(off, 'i8'),
        **{key: np.concatenate([v[key] for v in chunks]) for key in ('point', 'base', 'lit', 'nu', 'target', 'dloc')},
        loc=loc,
        weight=w,
        first=np.concatenate(first),
        ground_tr=tr,
        end_index=j.astype('i4'),
        end_fraction=frac,
        end_columns=col,
        hits_ground=hits_ground,
        wavelengths=s.wl.copy(),
        delta=np.array(s.delta),
    )
    self.meta['incoming_rays'] += len(w)
    self.meta['points'] += len(z['point'])
    self.meta['largest_block_bytes'] = max(self.meta['largest_block_bytes'], sum((v.nbytes for v in z.values())))
    return z
