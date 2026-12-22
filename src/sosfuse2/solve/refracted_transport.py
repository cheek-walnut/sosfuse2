"""CUDA direct-beam and curved observer rays: one launch covers a window of rays at every wavelength."""

import gc

import numpy as np

from ..backends.flags import MOMENTS, QUERY
from ..backends.cuda_source import kernel_source
from ..backends.sh_layout import FastTransport, combined_coefficients
from ..foundation import dependencies, paths
from ..rays.observer_refraction import knot_heights
from ..rays.shell_segments import R
from .transport_arguments import projection_arguments
from .transport_program import compile_entry

# Rays of one launch. The first window of a kind of launch is small; it grows while launches stay
# short, and later calls of the same kind start from the size reached.
FIRST_WINDOW, LARGEST_WINDOW = 1 << 11, 1 << 20
# Bytes of view-path knots in one launch, on the host and on the device.
KNOT_BYTES = 192 << 20
# Bytes of double-precision work arrays while knot_table() fills the directions of one start height.
KNOT_WORK_BYTES = 64 << 20


# Small device tables of the latest wavelengths; a launch with other wavelengths replaces them and the
# view-path knots made from them.
_TABLES = {}
_VIEWS = {}
# The large field table is one of the device constants of its solver, so whatever releases those
# constants (the end of a solve, a failed run) releases it too. Only first-order launches read it.
FIELD_TABLE = 'refracted_fields'
COMBINED_TABLE = 'refracted_combined'
# ObserverPath takes its tangent limit at the start of a ray below this zenith cosine.
TANGENT_COSINE = 1e-12
RADIUS_TOLERANCE, COSINE_TOLERANCE = 1e-9, 1e-11


def device_tables(kernel, s, c, fields):
    """Single-precision direct-beam tables of the distinct wavelengths, the field table when `fields`
    is true (None otherwise) and the table index of every lane."""
    beams = list(dict.fromkeys(c['solar_beams']))
    key = tuple(b.serial for b in beams)
    held = _TABLES.get('held')
    xp = kernel.xp
    if held is None or held['key'] != key or held['xp'] is not xp:
        _TABLES.clear()
        _VIEWS.clear()
        del held
        # The solver of the previous wavelengths, with its host tables, can wait in reference cycles.
        gc.collect()
        height = beams[0].height
        if any(b.height.shape != height.shape or b.fields.shape != beams[0].fields.shape for b in beams):
            raise ValueError('E_REFRACTION_BACKEND: solar tables of one launch need one height axis')
        # The upper part of the height axis is uniform; the kernel starts its row search there.
        step = float(np.median(np.diff(height)))
        held = dict(
            key=key,
            xp=xp,
            nh=np.int32(len(height)),
            nx=np.int32(beams[0].fields.shape[1]),
            height=xp.asarray(height, dtype='f4'),
            root=xp.asarray(np.sqrt(height), dtype='f4'),
            shift=xp.asarray(np.stack([b.limb_shift for b in beams]), dtype='f4'),
            bias=np.int32(len(height) - 1 - round(float(height[-1]) / step)),
            inverse_step=np.float32(1 / step),
            lanes={},
        )
        _TABLES['held'] = held
    table = None
    if fields:
        slot = kernel.device_constants.setdefault((id(s), FIELD_TABLE), {})
        if slot.get('key') != key:
            slot.clear()
            table = xp.empty((len(beams), *beams[0].fields.shape), 'f4')
            for row, beam in zip(table, beams):
                row.set(np.ascontiguousarray(beam.fields, 'f4'))
            slot.update(key=key, fields=table)
        table = slot['fields']
    order = tuple(key.index(b.serial) for b in c['solar_beams'])
    if order not in held['lanes']:
        held['lanes'][order] = xp.asarray(np.array(order, 'i4'))
    return held, table, held['lanes'][order]


def release_fields(kernel, s):
    """Take the field and combined tables of this solver off the device; the next launch loads them again."""
    kernel.device_constants.pop((id(s), FIELD_TABLE), None)
    kernel.device_constants.pop((id(s), COMBINED_TABLE), None)


def _groups(values, tolerance):
    """Labels of values that lie within the tolerance above the smallest value of their group."""
    if not len(values):
        return np.empty(0, np.int64)
    if float(values.max() - values.min()) <= tolerance:
        return np.zeros(len(values), np.int64)
    order = np.argsort(values, kind='stable')
    ordered = values[order]
    label = np.empty(len(values), np.int64)
    start = group = 0
    while start < len(ordered):
        stop = int(np.searchsorted(ordered, ordered[start] + tolerance, side='right'))
        label[order[start:stop]] = group
        start, group = stop, group + 1
    return label


def _ray_geometry_host(bundle):
    """Per-ray start radius, outward zenith cosine, unit rotation axis, cell starts, counts and dirs."""
    coords = bundle.host_coordinates
    offsets = np.asarray(coords['cell_off'], 'i8')
    counts = np.diff(offsets)
    cell_starts = np.asarray(coords['starts'], 'f8')
    cell_radius = np.linalg.norm(cell_starts, axis=1)
    cell_up = cell_starts / cell_radius[:, None]
    radius = np.repeat(cell_radius, counts)
    up = np.repeat(cell_up, counts, axis=0)
    d = np.asarray(coords['dirs'], 'f8')[: len(radius)]
    cosine = np.einsum('ni,ni->n', up, d)
    if (cosine < -1e-10).any():
        raise ValueError('E_REFRACTION_VIEW: expected an outward sky direction')
    cosine = np.maximum(cosine, 0)
    axis = np.cross(up, d)
    length = np.linalg.norm(axis, axis=1)
    axis = np.divide(axis, length[:, None], out=np.zeros_like(axis), where=length[:, None] > 1e-14)
    return radius, cosine, axis.astype('f4'), cell_starts, counts, d


def _classify_rays(radius, cosine):
    key = np.column_stack(
        (_groups(radius, RADIUS_TOLERANCE), cosine > TANGENT_COSINE, _groups(cosine, COSINE_TOLERANCE))
    )
    _, members, label = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return label.reshape(-1).astype('i4'), members


def view_classes(bundle):
    """Rays with the same start radius and zenith cosine share one view path at each wavelength.

    A ray that starts on the tangent limit of the path formulas never shares with one that does not.
    Returns the class of every ray, one member ray of each class, the unit rotation axes, and the
    start and direction of every ray.
    """
    radius, cosine, axis, cell_starts, counts, d = _ray_geometry_host(bundle)
    label, members = _classify_rays(radius, cosine)
    starts = np.repeat(cell_starts, counts, axis=0)
    return label, members, axis, starts, d


def _same_ray_classes(entry, xp, radius, cosine):
    """True when every ray of a bundle maps to the exact same cached view class and backend."""
    if entry.get('xp') is not xp:
        return False
    label = entry.get('ray_label_host')
    if label is None or len(label) != len(radius) or not len(radius):
        return False
    r_ref = entry['radius'][label]
    c_ref = entry['cosine'][label]
    return (
        float(np.abs(radius - r_ref).max()) <= RADIUS_TOLERANCE
        and float(np.abs(cosine - c_ref).max()) <= COSINE_TOLERANCE
        and np.array_equal(cosine > TANGENT_COSINE, c_ref > TANGENT_COSINE)
    )


def view_tables(kernel, bundle, tables, beams):
    """Classes and rotation axes of the rays and the description of the knot tables of the classes.

    Above the start ladder of observer_refraction.knot_heights, knot k of a class is the height row
    first_row + k of the solar table, where the kernel starts its knot search; knot_table() makes the
    values for a range of classes.
    """
    xp = kernel.xp
    held = bundle.__dict__.get('_refracted_view')
    if held is not None and held['key'] == tables['key'] and held['knots'].get('xp') is xp:
        return held
    radius, cosine, axis, cell_starts, counts, d = _ray_geometry_host(bundle)
    cached = _VIEWS.get(tables['key'], ())
    # Another bundle with identical per-ray (radius, cosine) layout (next solar elevation in make_table)
    # reuses both the knot tables and the device class-label array; only the rotated axis is uploaded.
    knots = next((v for v in cached if _same_ray_classes(v, xp, radius, cosine)), None)
    if knots is not None:
        held = dict(key=tables['key'], label=knots['ray_label'], axis=xp.asarray(axis), knots=knots)
        bundle._refracted_view = held
        return held
    label, members = _classify_rays(radius, cosine)
    radius_m = radius[members]
    cosine_m = cosine[members]
    # Another bundle with the same view classes in a different ray order or count reuses the knots.
    knots = next(
        (
            v
            for v in cached
            if v.get('xp') is xp
            and len(v['radius']) == len(radius_m)
            and float(np.abs(v['radius'] - radius_m).max()) <= RADIUS_TOLERANCE
            and float(np.abs(v['cosine'] - cosine_m).max()) <= COSINE_TOLERANCE
            and np.array_equal(v['cosine'] > TANGENT_COSINE, cosine_m > TANGENT_COSINE)
        ),
        None,
    )
    label_device = xp.asarray(label)
    if knots is None:
        starts = np.repeat(cell_starts, counts, axis=0)
        height = next(iter(beams)).height
        start = np.clip(radius_m - R, 0, height[-1])
        unique_start, inverse = np.unique(start, return_inverse=True)
        count = np.array([len(knot_heights(h0, height)) for h0 in unique_start])[inverse.reshape(-1)]
        first_row = len(height) - count
        knots = dict(
            xp=xp,
            classes=len(members),
            width=int(count.max()),
            radius=radius_m,
            cosine=cosine_m,
            start=starts[members],
            direction=d[members],
            count=xp.asarray(count.astype('i4')),
            first_row=xp.asarray(first_row.astype('i4')),
            ray_label_host=label,
            ray_label=label_device,
        )
        _VIEWS[tables['key']] = [*cached[-1:], knots]  # the latest two sets of classes
    held = dict(key=tables['key'], label=label_device, axis=xp.asarray(axis), knots=knots)
    bundle._refracted_view = held
    return held


def knot_table(knots, beams, lo, count):
    """Knots [t, arc shift, turn, stretch, index] of the classes lo .. lo + count - 1 at every distinct
    wavelength table: single precision [table, class, knot, 5]."""
    beams = list(dict.fromkeys(beams))
    out = np.zeros((len(beams), count, knots['width'], 5), 'f4')
    if count <= 0:
        return out
    starts = np.asarray(knots['start'][lo : lo + count], 'f8')
    dirs = np.asarray(knots['direction'][lo : lo + count], 'f8')
    r0 = np.linalg.norm(starts, axis=1)
    up = starts / r0[:, None]
    mu0 = np.clip(np.einsum('ni,ni->n', up, dirs), -1.0, 1.0)
    if (mu0 < -1e-10).any():
        raise ValueError('E_REFRACTION_VIEW: expected an outward sky direction')
    mu0 = np.maximum(mu0, 0.0)
    cosine_el = np.linalg.norm(np.cross(up, dirs), axis=1)
    for row, beam in zip(out, beams):
        bh = beam.height
        h0_all = np.clip(r0 - R, 0.0, bh[-1])
        beam_deriv = (
            beam.optical_radius_derivative()
            if hasattr(beam, 'optical_radius_derivative')
            else np.gradient((bh + R) * (beam.index - 1.0), bh, edge_order=2)
        )
        unique_h0, inverse = np.unique(h0_all, return_inverse=True)
        for g_idx, h0 in enumerate(unique_h0):
            members = np.flatnonzero(inverse == g_idx)
            h = knot_heights(h0, bh)
            m = len(h)
            n = np.interp(h, bh, beam.index)
            r = R + h
            g = r * n
            derivative = np.interp(h, bh, beam_deriv)
            jac = n / (1.0 + derivative)
            mid_jac = 0.5 * (jac[1:] + jac[:-1]) - 1.0
            root_jac = np.sqrt(jac)
            step = max(1, KNOT_WORK_BYTES // (16 * 8 * m))  # at most 16 arrays [direction, knot] at once
            for first in range(0, len(members), step):
                part = members[first : first + step]
                c_el = cosine_el[part, None]
                m0 = mu0[part, None]
                b = g[0] * c_el
                gap = (h - h0) * n + r[0] * (n - n[0]) + g[0] * (m0 * m0) / (1.0 + c_el)
                mu = np.sqrt(np.maximum(0.0, gap * (g + b))) / g
                theta = np.arctan2(mu, b / g)
                gap0 = (h - h0) + r[0] * (m0 * m0) / (1.0 + c_el)
                mu_straight = np.sqrt(gap0 * (r + r[0] * c_el)) / r
                theta0 = np.arctan2(mu_straight, (r[0] * c_el) / r)
                turn = np.zeros((len(part), m), 'f8')
                if m > 1:
                    turn[:, 1:] = np.cumsum((theta[:, 1:] - theta[:, :-1]) * mid_jac, axis=1)
                arc_shift = turn + theta - theta0
                stretch = np.divide(mu_straight, mu, out=np.broadcast_to(root_jac, mu.shape).copy(), where=mu > 1e-12)
                t = r * mu_straight - r[0] * m0
                t[:, 0] = 0.0
                row[part, :m, 0] = t
                row[part, :m, 1] = arc_shift
                row[part, :m, 2] = turn
                row[part, :m, 3] = stretch
                row[part, :m, 4] = n
    return out


def _combined_table(kernel, s, c, source, table_query):
    """Combined SH source plane; cached on the solver across batches of a table query."""
    xp = kernel.xp
    skip_thin = c['sh_combine_skip']
    if not table_query:
        return combined_coefficients(source, c, kernel.L, xp, skip_thin=skip_thin)
    slot = kernel.device_constants.setdefault((id(s), COMBINED_TABLE), {})
    if (
        slot.get('source') is source
        and slot.get('xp') is xp
        and slot.get('L') == kernel.L
        and slot.get('skip_thin') == skip_thin
    ):
        return slot['combined']
    slot.clear()
    combined = combined_coefficients(source, c, kernel.L, xp, skip_thin=skip_thin)
    slot.update(source=source, xp=xp, L=kernel.L, skip_thin=skip_thin, combined=combined)
    return combined


def compile_options(kernel, W, first):
    physical = tuple(f for f in kernel.flags if f in ('STRATO', 'TROPO_MIE', 'AEROSOL_2L'))
    layout = FastTransport(kernel.L, W, 'none')
    return (*kernel.transport_options(layout, (*physical, 'LAUNCH_RAY_LIMIT'), (), first, MOMENTS, False), '--ftz=true')


def ray_source(order):
    """Append the refracted ray entry point to the common CUDA translation unit."""
    return kernel_source(order) + '\n' + (paths.PKG / dependencies.REFRACTED_CUDA_SOURCE).read_text(encoding='utf-8')


def ray_program(kernel, W, first):
    options = compile_options(kernel, W, first)
    key = ('refracted_rays', kernel.L, options)
    if key not in kernel.raw:
        code = ray_source(kernel.L)
        kernel.raw[key] = compile_entry(kernel.xp, 'refracted_rays', (code, options))
    return kernel.raw[key]


def _medium_arguments(c, dc, nq, tables, fields, lanes, source, combined):
    """Fixed tail of refracted_rays. Keep the names in the order used by backends/refracted.cu."""
    null = np.uint64(0)
    profile = c.get('density_optics', {})
    layer = c.get('strato_profile', {})
    nsh = len(c['sun_h'])
    return dict(
        nq=np.int32(nq),
        u=dc['u'],
        wu=dc['wu'],
        nh=np.int32(len(c['h'])),
        nc=np.int32(len(c['chi'])),
        h=dc['h'],
        chi=dc['chi'],
        hr=dc['hr'],
        ha=dc['ha'],
        aa=dc['aa'],
        bb=dc['bb'],
        dd=dc['dd'],
        ext=dc['ext'],
        asca=dc['asca'],
        gm=dc['gm'],
        goff=dc['goff'],
        gdir=dc['gdir'],
        gval=dc['gval'],
        aerosol_g=c['g'],
        mix=c['mix'],
        height=c['height'],
        profile_table=dc.get('profile_table', null),
        mask=np.int32(profile.get('mask', 0)),
        air_surface=np.float32(profile.get('air_surface', 1)),
        aer2=dc['sun_h'][nsh:] if 'aer2' in c else null,
        st_ext=dc.get('strato_ext', null),
        st_sca=dc.get('strato_sca', null),
        st_chi=dc.get('strato_chi', null),
        st_density=dc.get('strato_density', null),
        st_center=np.float32(layer.get('center', 0)),
        st_sigma=np.float32(layer.get('sigma', 1)),
        st_norm=np.float32(layer.get('norm', 1)),
        lane_table=lanes,
        beam_h=tables['height'],
        beam_root=tables['root'],
        shift=tables['shift'],
        fields=null if fields is None else fields,
        nbh=tables['nh'],
        nbx=tables['nx'],
        beam_bias=tables['bias'],
        beam_inverse_step=tables['inverse_step'],
        sun_h=dc['sun_h'],
        sun_col=dc['sun_col'],
        sun_st=dc.get('strato_sun_col', null),
        nsh=np.int32(nsh),
        nsx=np.int32(c['sun_col'].shape[1]),
        src=source,
        combined=combined,
    )


def _view_arguments(view, group):
    """Straight rays need no knots. Curved launches cover a contiguous range of view classes."""
    if group is None:
        label = axis = table = counts = rows = np.uint64(0)
        lo, count, width = 0, 1, 1
    else:
        lo, count, table = group
        label, axis = view['label'], view['axis']
        knots = view['knots']
        counts, rows, width = knots['count'], knots['first_row'], knots['width']
    return dict(
        ray_class=label,
        ray_axis=axis,
        knots=table,
        knot_count=counts,
        knot_row=rows,
        class_lo=np.int32(lo),
        nclass=np.int32(count),
        knot_stride=np.int32(width),
    )


class _Rays:
    """Arguments shared by the launches of one transport call."""

    def __init__(self, kernel, bundle, s, field, first, curved, direct_only, *, table_query=False):
        xp = kernel.xp
        c = kernel.setup(s, bundle.nq)
        dc = kernel.constants_device(s, bundle.nq)
        self.kernel, self.bundle, self.W, self.c, self.dc = kernel, bundle, s.W, c, dc
        tables, fields, lanes = device_tables(kernel, s, c, first)
        self.beams = c['solar_beams']
        source = xp.ascontiguousarray(field, dtype='f4')
        combined = np.uint64(0)
        skip_thin = False
        if c.get('sh_combine') and not first:
            combined = _combined_table(kernel, s, c, source, table_query)
            skip_thin = bool(c.get('sh_combine_skip') and len(c['h']) <= 128)

        a = bundle.arrays
        self.geometry = dict(
            cell_off=a['cell_off'],
            ncell=np.int32(bundle.cells),
            starts=a['starts'],
            targets=a['targets'],
            dirs=a['dirs'],
            ray_geometry=a['ray_geometry'],
            edge_off=a['edge_off'],
            edges=a['edges'],
            lower=a['lower'],
        )
        self.view = view_tables(kernel, bundle, tables, self.beams) if curved else None
        self.mode = np.int32(int(curved) | (int(direct_only) << 1) | (int(skip_thin) << 2))
        self.medium = _medium_arguments(c, dc, bundle.nq, tables, fields, lanes, source, combined)
        self.raw = ray_program(kernel, s.W, first)
        self.lanes = 16 if s.W == 15 else s.W
        self.kind = (bool(first), bool(curved), int(bundle.nq), int(s.W))
        self.limit = kernel.__dict__.setdefault('_refracted_windows', {}).get(self.kind, FIRST_WINDOW)
        target = kernel.budget.device()[1].get('launch_target_seconds')
        self.target = float(target) if target else 2.5
        self.crossings = None

    def groups(self):
        """Class ranges whose knot tables fit the budget of one launch, on the host and on the device;
        [None] on straight rays. A range without a table is built by its launch."""
        if self.view is None:
            return [None]
        knots = self.view['knots']
        classes = knots['classes']
        step = max(1, KNOT_BYTES // (len(dict.fromkeys(self.beams)) * knots['width'] * 20))
        if step >= classes:
            if 'device' not in knots:
                knots['device'] = self.kernel.xp.asarray(knot_table(knots, self.beams, 0, classes))
            return [(0, classes, knots['device'])]
        return [(lo, min(step, classes - lo), None) for lo in range(0, classes, step)]

    def windows(self):
        """Apply the updated limit after each timed launch."""
        begin = 0
        while begin < self.bundle.rays:
            end = min(self.bundle.rays, begin + self.limit)
            yield begin, end
            begin = end

    def arguments(self, begin, end, out, group):
        return dict(
            ray_lo=np.int64(begin),
            nr=np.int32(end - begin),
            mode=self.mode,
            **self.geometry,
            **_view_arguments(self.view, group),
            **self.medium,
            out=out,
            crossings=np.uint64(0) if self.crossings is None else self.crossings[begin:end],
        )

    def launch(self, begin, end, out, group=None):
        """Write rays [begin, end) to out[ray - begin, wavelength, 4]."""
        block = 128
        count = end - begin
        blocks = (count * self.lanes + block - 1) // block
        args = self.arguments(begin, end, out, group)
        metrics = self.kernel.metrics
        metrics['refracted_largest_window'] = max(metrics.get('refracted_largest_window', 0), count)
        return self.kernel.budget.timed_launch(
            'refracted_rays', self.raw, (blocks,), (block,), tuple(args.values()), 0, count, cum=(0, count)
        )

    def radiance(self):
        """A ray belongs to exactly one class group. Other groups leave that output row alone."""
        xp = self.kernel.xp
        values = xp.empty((self.bundle.rays, self.W, 4), 'f4')
        groups = self.groups()
        if len(groups) > 1:
            values.fill(0)
        for group in groups:
            if group is not None and group[2] is None:
                lo, count, _ = group
                table = knot_table(self.view['knots'], self.beams, lo, count)
                group = (lo, count, xp.asarray(table))
                del table
            for begin, end in self.windows():
                self.grow(self.launch(begin, end, values[begin:end], group))
        return values

    def grow(self, seconds):
        if seconds < self.target / 4:
            self.limit = min(LARGEST_WINDOW, self.limit * 4)
        elif seconds < self.target / 2:
            self.limit = min(LARGEST_WINDOW, self.limit * 2)
        elif seconds > self.target:
            self.limit = max(FIRST_WINDOW, self.limit // 2)
        self.kernel._refracted_windows[self.kind] = self.limit


def _view_rays(kernel, bundle, s, field, first, *, table_query=False):
    """Trace the curved viewing paths with both direct and ground-reflected light."""
    rays = _Rays(kernel, bundle, s, field, first, True, False, table_query=table_query)
    return rays.radiance()


def _project_direct(rays, project, cell, stop, ray_base, radiance):
    """Project one buffer of whole cells, with local output rows and absolute ray offsets."""
    kernel = rays.kernel
    arrays, dc = rays.bundle.arrays, rays.dc
    cells = stop - cell
    moments = kernel.xp.empty((cells, 4 + kernel.K, rays.W), 'f4')
    flux = kernel.xp.empty((cells, rays.W), 'f4')
    args = dict(
        cell_off=arrays['cell_off'][cell:],
        targets=arrays['targets'][cell:],
        dirs=arrays['dirs'],
        weights=arrays['weights'],
        aa=dc['aa'],
        bb=dc['bb'],
        dd=dc['dd'],
        albedo=np.float32(rays.c['albedo']),
        moments=moments,
        flux=flux,
    )
    for start in range(0, cells, 32):
        end = min(start + 32, cells)
        params = projection_arguments(args, start, end, ray_base, radiance)
        kernel.budget.timed_launch('refracted_project', project, (end - start,), (256,), params, 0, end - start)
    return moments, flux


def _direct_rays(kernel, bundle, s, field, phase, values):
    """Direct beam on straight rays, added to the ground-reflected terms of the straight transport."""
    xp = kernel.xp
    rays = _Rays(kernel, bundle, s, field, True, False, True)
    if phase == QUERY:
        _, _, ground = values
        for begin, end in rays.windows():
            direct = xp.empty((end - begin, s.W, 4), 'f4')
            rays.grow(rays.launch(begin, end, direct))
            ground[begin:end] += direct
            del direct
        return None, None, ground
    # phase 0 returns moments and the ground flux; phase 1 (ground cells) the flux only.
    moments, flux, _ = values
    project = kernel.fl_project_kernel(s.W, options=compile_options(kernel, s.W, True))
    offsets = np.asarray(kernel.host(bundle.arrays['cell_off']), 'i8')
    cell = 0
    buffer = None
    while cell < bundle.cells:
        # Whole cells up to the current ray window; one cell larger than the window goes alone.
        stop = int(np.searchsorted(offsets, offsets[cell] + rays.limit, side='right')) - 1
        stop = min(bundle.cells, max(cell + 1, stop))
        begin, end = int(offsets[cell]), int(offsets[stop])
        if buffer is None or len(buffer) < end - begin:
            buffer = None
            buffer = xp.empty((end - begin, s.W, 4), 'f4')
        rays.grow(rays.launch(begin, end, buffer))
        part_m, part_f = _project_direct(rays, project, cell, stop, begin, buffer)
        if phase == MOMENTS:
            moments[cell:stop] += part_m
        flux[cell:stop] += part_f
        del part_m, part_f
        cell = stop
    return moments, flux, None


def launch(kernel, bundle, s, field, first, phase, boundary, *, timed=False, table_query=False):
    curved = getattr(bundle, 'curved_view', False)
    if curved and (phase != QUERY or boundary is not None):
        raise ValueError('E_REFRACTION_VIEW: curved paths require an observer query')
    if not curved and not first:
        raise ValueError('E_REFRACTION_BACKEND: straight rays reach this path for first-order light only')
    if not hasattr(bundle, 'host_coordinates') or 'ray_geometry' not in bundle.arrays:
        raise ValueError('E_REFRACTION_BACKEND: the bundle needs device ray constants')
    metric = 'refracted_view_rays' if curved else 'refracted_solar_rays'
    kernel.metrics[metric] = kernel.metrics.get(metric, 0) + bundle.rays
    if timed:
        begin_event, end_event = kernel.xp.cuda.Event(), kernel.xp.cuda.Event()
        begin_event.record()
    try:
        if curved:
            values = _view_rays(kernel, bundle, s, field, first, table_query=table_query)
            result = None, None, values
            kernel.metrics['launches'] += 1
            kernel.metrics['query_launches'] += 1
        else:
            # The straight transport supplies ground and boundary light. Add the bent direct beam once.
            ground = kernel.launch(
                bundle, s, field, first, phase, boundary, False, table_query=table_query, _direct_sun=False
            )
            result = _direct_rays(kernel, bundle, s, field, phase, ground)
    except BaseException:
        release_fields(kernel, s)
        raise
    kernel.memory()
    if timed:
        end_event.record()
        end_event.synchronize()
        kernel.cuda_events.append(float(kernel.xp.cuda.get_elapsed_time(begin_event, end_event) / 1000))
    if phase != QUERY:
        release_fields(kernel, s)  # the source iteration follows; view queries keep the table between bundles
    return result


def limb_crossings(kernel, bundle, s):
    """Crossings of the refracted solar limb that the device finds on every ray and wavelength of a
    view bundle: integers [ray, wavelength]."""
    xp = kernel.xp
    curved = getattr(bundle, 'curved_view', False)
    field = xp.zeros((s.geo.ns, 1, s.W), 'f4')
    rays = _Rays(kernel, bundle, s, field, True, curved, not curved)
    rays.crossings = xp.zeros((bundle.rays, s.W), 'i4')
    rays.radiance()
    return kernel.host(rays.crossings)
