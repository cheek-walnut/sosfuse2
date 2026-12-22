"""Integrate endpoint columns without computing the optical prefix at each node.

The public entry point is integrate(). The shared Gauss–Legendre walk keeps the
segment order, XYZ summation and per-component reductions from geometry_segments.
"""

from dataclasses import dataclass

import numpy as np

from ..atmosphere import native_columns
from ..atmosphere.components import MOLECULAR_COLUMNS, NCOMP  # noqa: F401  (sun_parallel checks the column layout)
from ..atmosphere.density import replace
from ..foundation import numpy_primitives
from ..foundation.top import Domain

# Altitude origin of the consuming profiles, independent of a custom probe's geometry.
_RADIUS_KM = 6371.0

# Match enum profile_kind and its input vector lengths in atmosphere/native_columns.c.
_EXPONENTIAL, _TWO_LAYER, _MOLECULAR, _STRATOSPHERE = range(4)
_PARAMETER_COUNTS = (1, 7, 0, 3)


def _plain_rays(p, d):
    return (
        type(d) is np.ndarray
        and type(p) is np.ndarray
        and d.ndim == 2
        and d.shape[1] == 3
        and d.dtype == np.float64
        and p.dtype == np.float64
    )


@dataclass(frozen=True, slots=True, eq=False)
class _NativeProfile:
    """Profile-specific inputs to the C99 segment loop, in km."""

    kind: int
    parameters: np.ndarray
    table: np.ndarray | None = None
    step: float = 1.0
    mask: int = 0
    air_end: float = np.inf
    lower_end: float = np.inf
    cap: float = np.inf

    def accumulate(self, loops, p, d, edges, nodes, weights, out):
        """Check every buffer passed through ctypes. On failure discard partial C sums."""
        arrays = [np.require(v, dtype='f8', requirements=['C', 'A']) for v in (p, d, edges, nodes, weights)]
        shapes = (d.shape, d.shape, (len(d), edges.shape[1]), nodes.shape, nodes.shape)
        for array, shape in zip(arrays, shapes, strict=True):
            native_columns.buffer(array, shape)
        native_columns.buffer(self.parameters, (_PARAMETER_COUNTS[self.kind],))
        if self.kind == _STRATOSPHERE:
            table = np.empty(0)
            output_shape = (len(d),)
        else:
            molecular = self.kind == _MOLECULAR
            table = native_columns.buffer(self.table, (len(self.table), 4 if molecular else 2))
            output_shape = (len(d), 4 if molecular else NCOMP)
        native_columns.buffer(out, output_shape, writable=True)
        rc = loops.profile_columns(
            len(d),
            edges.shape[1],
            len(nodes),
            *arrays,
            _RADIUS_KM,
            self.kind,
            self.mask,
            self.parameters,
            len(table),
            self.step,
            table,
            self.air_end,
            self.lower_end,
            self.cap,
            out,
        )
        if rc:
            out.fill(0)
        return rc == 0


def _interpolation_table(values):
    """Store each sample and its forward difference side by side."""
    return np.ascontiguousarray(np.column_stack((values, np.diff(values, axis=0, append=values[-1:]))), 'f8')


def _legacy_profile(binding):
    from ..atmosphere import density_profiles as density, tropo_profile
    from . import shell_segments as shell

    profile = binding.args[0]
    if type(profile) is tropo_profile.ExponentialProfile:
        parameters = np.array([profile.height], 'f8')
        kind = _EXPONENTIAL
    else:
        parameters = np.require(profile.vector, dtype='f8', requirements=['C', 'A'])
        kind = _TWO_LAYER
    domain = binding.keywords.get('domain') or Domain()
    z, no2, _ = density.no2_asset()
    if (
        len(z) < 2
        or z.shape != no2.shape
        or z[0] != 0
        or z[1] <= 0
        or not np.all(np.diff(z) == z[1])
        or not 0 <= domain.lower_end <= z[-1]
    ):
        return None
    extended = domain.top_km > shell.TOP_KM
    return _NativeProfile(
        kind,
        parameters,
        _interpolation_table(no2[:, None]),
        step=z[1] - z[0],
        air_end=domain.air_end if extended else np.inf,
        lower_end=domain.lower_end if extended else np.inf,
        cap=domain.lower_end,
    )


def _molecular_profile(optics):
    from ..atmosphere import density_profiles as density

    rows = density.check_consumed(optics, where='profiles')
    domain = density.domain_of(optics)
    density.grid(rows, step=domain.step_km, top_km=domain.top_km)
    if type(optics['table']) is not np.ndarray or optics['table'].dtype != np.float64:
        return None
    extended = domain.top_km > density.top.NORMALIZATION_TOP_KM
    return _NativeProfile(
        _MOLECULAR,
        np.empty(0),
        _interpolation_table(optics['table'][:, :2]),
        step=domain.step_km,
        mask=optics['mask'],
        air_end=domain.air_end if extended else np.inf,
        lower_end=domain.lower_end if extended else np.inf,
    )


def _standard_probe(old):
    from . import shell_segments as shell

    return (
        Domain is numpy_primitives.DOMAIN
        and numpy_primitives.standard_numpy(np)
        and shell.standard_probe(old)
        and numpy_primitives.standard_domain(getattr(old, 'domain', Domain()))
    )


def _profile_columns(p, d, edges, old, n, optics):
    """Try a standalone native integral. Custom hooks keep the Python walk."""
    from ..atmosphere import density_profiles as density
    from . import shell_segments as shell

    if not _standard_probe(old) or not _plain_rays(p, d) or NCOMP != 5 or not len(d):
        return None
    if optics is None:
        binding = getattr(old, 'profiles', None)
        if not shell.standard_binding(binding):
            return None
    elif (
        type(optics) is not dict
        or not density.standard_molecular()
        or not numpy_primitives.standard_numpy(density.np)
        or not numpy_primitives.standard_domain(density.domain_of(optics))
    ):
        return None
    loops = native_columns.load()
    if loops is None:
        return None
    edges = _edges(p, d, old, edges)
    if (
        type(edges) is not np.ndarray
        or edges.ndim != 2
        or len(edges) != len(d)
        or edges.dtype != np.float64
        or not np.any(np.diff(edges, axis=1) > 1e-8)
    ):
        return None

    profile = _legacy_profile(binding) if optics is None else _molecular_profile(optics)
    if profile is None:
        return None
    nodes, weights = old.probe.gl(n)
    if (
        type(nodes) is not np.ndarray
        or type(weights) is not np.ndarray
        or nodes.ndim != 1
        or nodes.shape != weights.shape
        or nodes.dtype != np.float64
        or weights.dtype != np.float64
    ):
        return None
    out = np.zeros((len(d), NCOMP if optics is None else 4))
    return out if profile.accumulate(loops, p, d, edges, nodes, weights, out) else None


def _edges(p, d, old, edges=None):
    if edges is not None:
        return edges
    edges = old.probe.boundaries(p, d)
    end = edges[:, -1]
    dot = np.sum(p * d, -1)
    pp = np.sum(p * p, -1)
    return _add_shells(edges, end, dot, pp, getattr(old, 'domain', Domain()), _RADIUS_KM)


def _add_shells(edges, end, dot, pp, domain, radius):
    more = []
    for height in domain.extra_shells:
        disc = dot * dot - pp + (radius + height) ** 2
        for sign in (-1, 1):
            root = -dot + sign * np.sqrt(np.maximum(disc, 0))
            more.append(np.where((disc > 0) & (root > 0) & (root < end), root, end))
    return np.sort(np.column_stack([edges, *more]), axis=-1)


def _plain_layer(p, d, profile):
    return (
        _plain_rays(p, d)
        and type(profile) is dict
        and all(type(profile.get(k)) in (float, int, np.float64) for k in ('center', 'sigma', 'norm'))
        and ('end_km' not in profile or type(profile['end_km']) in (float, int, np.float64))
        and profile['sigma'] > 0
        and profile['norm'] > 0
    )


def strato_columns(p, d, binding, profile, n, out, backend):
    """Accumulate native stratospheric columns or return False for the NumPy fallback."""
    from . import shell_segments as shell

    if (
        backend is not np
        or not _plain_layer(p, d, profile)
        or not numpy_primitives.standard_numpy(np)
        or not shell.plain_geometry(binding)
    ):
        return False
    loops = native_columns.load()
    if loops is None:
        return False
    domain = binding.keywords.get('domain') or shell.Domain()
    edges = shell.boundaries(p, d, domain=domain)
    edges = _add_shells(edges, edges[:, -1], np.sum(p * d, -1), np.sum(p * p, -1), domain, shell.R)
    return _integrate_layer(loops, p, d, edges, *shell.gl(n), profile, out)


def _integrate_layer(loops, p, d, edges, u, w, profile, out):
    if type(u) is not np.ndarray or type(w) is not np.ndarray or u.ndim != 1 or u.shape != w.shape:
        return False
    params = np.array([profile['center'], profile['sigma'], profile['norm']], 'f8')
    layer = _NativeProfile(_STRATOSPHERE, params, lower_end=profile.get('end_km', np.inf))
    return layer.accumulate(loops, p, d, edges, u, w, out)


def segments(p, d, old, n, edges=None):
    edges = _edges(p, d, old, edges)
    u, wu = old.probe.gl(n)
    for k in range(edges.shape[1] - 1):
        active = np.flatnonzero(edges[:, k + 1] - edges[:, k] > 1e-8)
        if not len(active):
            continue
        a, b = edges[active, k, None], edges[active, k + 1, None]
        pa, da = p[active], d[active]
        ra = np.sum((pa + a * da) ** 2, -1)
        rb = np.sum((pa + b * da) ** 2, -1)
        lower = (ra <= rb)[:, None]
        t = np.where(lower, a + (b - a) * u * u, b - (b - a) * (1 - u) ** 2)
        ds = np.where(lower, 2 * (b - a) * u * wu, 2 * (b - a) * (1 - u) * wu)
        # Equivalent to np.sum(q*q, -1) for a trailing axis of length three.
        radius2 = np.square(pa[:, None, 0] + t * da[:, None, 0])
        for axis in (1, 2):
            radius2 += np.square(pa[:, None, axis] + t * da[:, None, axis])
        yield active, np.sqrt(radius2), ds


DEFAULT_SEGMENTS = segments


def _check_directions(d):
    if isinstance(d, np.ndarray) and (d.ndim != 2 or d.shape[1] != 3):
        raise ValueError('E_COLUMN_RAYS: expected Cartesian direction vectors')


def _check_edges(edges, rays):
    # Include ndarray subclasses. In particular, never broadcast one masked row to every ray.
    if isinstance(edges, np.ndarray) and (edges.ndim != 2 or edges.shape[0] != rays or not edges.shape[1]):
        raise ValueError('E_COLUMN_RAYS: expected one nonempty edge vector per ray')


def _absorption_columns(p, d, old, edges, optics):
    """Layered monochromatic absorption uses the exact path length through each shell."""
    from ..atmosphere.density import exact_profile_columns

    _check_directions(d)
    _check_edges(edges, len(d))
    end = old.probe.boundaries(np.broadcast_to(p, d.shape), d)[:, -1] if edges is None else edges[:, -1]
    if np.shape(end) != (len(d),):
        raise ValueError('E_COLUMN_RAYS: expected one nonempty edge vector per ray')
    return exact_profile_columns(p, d, end, optics)


def _try_strato_walk(p, d, old, n, edges, profile, out):
    from ..atmosphere import stratosphere

    if (
        stratosphere.density is not stratosphere.COLUMN_DENSITY
        or stratosphere.np is not np
        or not _plain_layer(p, d, profile)
        or not _standard_probe(old)
    ):
        return False
    if edges is not None and (type(edges) is not np.ndarray or edges.dtype != np.float64):
        return False
    loops = native_columns.load()
    if loops is None:
        return False
    cut = _edges(p, d, old, edges)
    return _integrate_layer(loops, p, d, cut, *old.probe.gl(n), profile, out)


def _quadrature_columns(p, d, old, n, edges, legacy, optics, profile):
    """Use a compiled loop for one standard profile or share the nodes between all requested profiles."""
    from ..atmosphere.density_profiles import molecular_profiles
    from ..atmosphere.stratosphere import density

    walk = segments
    if walk is DEFAULT_SEGMENTS:
        _check_edges(edges, len(d))
        legacy_only = legacy is True and optics is None
        molecular_only = legacy is False and optics is not None
        if profile is None and (legacy_only or molecular_only):
            values = _profile_columns(p, d, edges, old, n, optics)
            if values is not None:
                return (values, None, None) if legacy else (None, values, None)

    base = np.zeros((len(d), NCOMP)) if legacy else None
    corrected = np.zeros((len(d), 4)) if optics is not None else None
    strato = np.zeros(len(d)) if profile is not None else None
    strato_only = legacy is False and optics is None and strato is not None
    if walk is DEFAULT_SEGMENTS and strato_only and _try_strato_walk(p, d, old, n, edges, profile, strato):
        return None, None, strato

    for active, r, ds in walk(p, d, old, n, edges):
        h = r - _RADIUS_KM
        if base is not None:
            base[active] += np.sum(old.profiles(h) * ds[..., None], axis=1)
        if corrected is not None:
            corrected[active] += np.sum(molecular_profiles(h, optics) * ds[..., None], axis=1)
        if strato is not None:
            strato[active] += np.sum(density(h, profile) * ds, axis=1)
    return base, corrected, strato


def _profile_integrals(p, d, old, n, *, legacy, optics, profile, edges, main):
    if main:
        from ..atmosphere import slant_columns

        if old.columns.main_method != 'gl24':
            return slant_columns.integrate(p, d, old, legacy=legacy, optics=optics, profile=profile, edges=edges)
    if segments is DEFAULT_SEGMENTS:
        _check_directions(d)
    p = np.broadcast_to(p, np.shape(d))
    base, corrected, strato = _quadrature_columns(p, d, old, n, edges, legacy, optics, profile)
    if corrected is not None:
        from ..atmosphere.density import exact_profile_columns

        # Always take NO2 and O4 from the exact integral. A custom probe
        # supplies this endpoint separately, after the quadrature walk.
        end = old.probe.boundaries(p, d)[:, -1] if edges is None else edges[:, -1]
        corrected[:, 2:] = exact_profile_columns(p, d, end, optics, selected=(2, 3))[:, 2:]
    return base, corrected, strato


def integrate(p, d, old, n=24, *, legacy=False, optics=None, profile=None, edges=None, main=False):
    """Return legacy, molecular and stratospheric columns, with None for each unrequested group.

    Main rays follow the configured column method. Other rays use the probe's
    quadrature. Layered absorption overrides both for the molecular group.
    """
    if optics is not None and 'absorption_wavelength_nm' in optics:
        if isinstance(edges, (list, tuple)):
            edges = np.asarray(edges, 'f8')
        corrected = _absorption_columns(p, d, old, edges, optics)
        if not legacy and profile is None:
            return None, corrected, None
        base, _, strato = _profile_integrals(
            p, d, old, n, legacy=legacy, optics=None, profile=profile, edges=edges, main=main
        )
        return base, corrected, strato
    return _profile_integrals(p, d, old, n, legacy=legacy, optics=optics, profile=profile, edges=edges, main=main)


DEFAULT_INTEGRATE, DEFAULT_REPLACE = integrate, replace
