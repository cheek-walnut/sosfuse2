"""CUDA direct-beam and curved observer rays: one launch covers a window of rays at every wavelength."""

import gc

import numpy as np

from ..backends.sh_layout import FastTransport, combined_coefficients, kernel_source
from ..foundation import dependencies, paths
from ..rays.observer_refraction import knot_heights
from ..rays.shell_segments import R

# Rays of one launch. The first window of a kind of launch is small; it grows while launches stay
# short, and later calls of the same kind start from the size reached.
FIRST_WINDOW, LARGEST_WINDOW = 1 << 11, 1 << 20
# Bytes of view-path knots in one launch, on the host and on the device.
KNOT_BYTES = 192 << 20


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
            key=key, xp=xp, nh=np.int32(len(height)), nx=np.int32(beams[0].fields.shape[1]),
            height=xp.asarray(height, dtype='f4'), root=xp.asarray(np.sqrt(height), dtype='f4'),
            shift=xp.asarray(np.stack([b.limb_shift for b in beams]), dtype='f4'),
            bias=np.int32(len(height) - 1 - round(float(height[-1]) / step)), inverse_step=np.float32(1 / step),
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
    knots = next((v for v in cached if v.get('xp') is xp and len(v['radius']) == len(radius_m)
                  and float(np.abs(v['radius'] - radius_m).max()) <= RADIUS_TOLERANCE
                  and float(np.abs(v['cosine'] - cosine_m).max()) <= COSINE_TOLERANCE
                  and np.array_equal(v['cosine'] > TANGENT_COSINE, cosine_m > TANGENT_COSINE)), None)
    label_device = xp.asarray(label)
    if knots is None:
        starts = np.repeat(cell_starts, counts, axis=0)
        height = next(iter(beams)).height
        start = np.clip(radius_m - R, 0, height[-1])
        unique_start, inverse = np.unique(start, return_inverse=True)
        count = np.array([len(knot_heights(h0, height)) for h0 in unique_start])[inverse.reshape(-1)]
        first_row = len(height) - count
        knots = dict(
            xp=xp, classes=len(members), width=int(count.max()), radius=radius_m, cosine=cosine_m,
            start=starts[members], direction=d[members],
            count=xp.asarray(count.astype('i4')), first_row=xp.asarray(first_row.astype('i4')),
            ray_label_host=label, ray_label=label_device,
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
            c_el = cosine_el[members, None]
            m0 = mu0[members, None]
            b = g[0] * c_el
            gap = (h - h0) * n + r[0] * (n - n[0]) + g[0] * (m0 * m0) / (1.0 + c_el)
            mu = np.sqrt(np.maximum(0.0, gap * (g + b))) / g
            theta = np.arctan2(mu, b / g)
            gap0 = (h - h0) + r[0] * (m0 * m0) / (1.0 + c_el)
            mu_straight = np.sqrt(gap0 * (r + r[0] * c_el)) / r
            theta0 = np.arctan2(mu_straight, (r[0] * c_el) / r)
            turn = np.zeros((len(members), m), 'f8')
            if m > 1:
                turn[:, 1:] = np.cumsum((theta[:, 1:] - theta[:, :-1]) * mid_jac, axis=1)
            arc_shift = turn + theta - theta0
            stretch = np.divide(mu_straight, mu, out=np.broadcast_to(root_jac, mu.shape).copy(), where=mu > 1e-12)
            t = r * mu_straight - r[0] * m0
            t[:, 0] = 0.0
            row[members, :m, 0] = t
            row[members, :m, 1] = arc_shift
            row[members, :m, 2] = turn
            row[members, :m, 3] = stretch
            row[members, :m, 4] = n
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
    return (*kernel.transport_options(layout, (*physical, 'LAUNCH_RAY_LIMIT'), (), first, 0, False), '--ftz=true')


def ray_program(kernel, W, first):
    options = compile_options(kernel, W, first)
    key = ('refracted_rays', kernel.L, options)
    if key not in kernel.raw:
        code = kernel_source(kernel.L) + '\n' + (paths.PKG / dependencies.REFRACTED_CUDA_SOURCE).read_text()
        kernel.raw[key] = kernel.xp.RawKernel(code, 'refracted_rays', options=options, backend='nvrtc')
    return kernel.raw[key]


class _Rays:
    """Arguments shared by the launches of one transport call."""

    def __init__(self, kernel, bundle, s, field, first, curved, direct_only, *, table_query=False):
        xp = kernel.xp
        c = kernel.setup(s, bundle.nq)
        dc = kernel.constants_device(s, bundle.nq)
        self.kernel, self.bundle, self.W, self.c, self.dc = kernel, bundle, s.W, c, dc
        tables, fields, lanes = device_tables(kernel, s, c, first)
        self.beams = c['solar_beams']
        I, F = np.int32, np.float32
        null = np.uint64(0)
        source = xp.ascontiguousarray(field, dtype='f4')
        combined = null
        skip_thin = False
        if c.get('sh_combine') and not first:
            combined = _combined_table(kernel, s, c, source, table_query)
            skip_thin = bool(c.get('sh_combine_skip') and len(c['h']) <= 128)
        profile = c.get('density_optics', {})
        layer = c.get('strato_profile', {})
        aer2 = dc['sun_h'][len(c['sun_h']):] if 'aer2' in c else null
        a = bundle.arrays
        self.geometry = (a['cell_off'], I(bundle.cells), a['starts'], a['targets'], a['dirs'], a['ray_geometry'],
                         a['edge_off'], a['edges'], a['lower'])
        self.view = view_tables(kernel, bundle, tables, c['solar_beams']) if curved else None
        self.mode = I(int(curved) + 2 * int(direct_only) + 4 * int(skip_thin))
        self.medium = (
            I(bundle.nq), dc['u'], dc['wu'], I(len(c['h'])), I(len(c['chi'])),
            *(dc[k] for k in ('h', 'chi', 'hr', 'ha', 'aa', 'bb', 'dd', 'ext', 'asca', 'gm', 'goff', 'gdir', 'gval')),
            c['g'], c['mix'], c['height'], dc.get('profile_table', null), I(profile.get('mask', 0)),
            F(profile.get('air_surface', 1)), aer2,
            *(dc.get(k, null) for k in ('strato_ext', 'strato_sca', 'strato_chi', 'strato_density')),
            F(layer.get('center', 0)), F(layer.get('sigma', 1)), F(layer.get('norm', 1)),
            lanes, tables['height'], tables['root'], tables['shift'], null if fields is None else fields,
            tables['nh'], tables['nx'],
            tables['bias'], tables['inverse_step'], dc['sun_h'], dc['sun_col'], dc.get('strato_sun_col', null),
            I(len(c['sun_h'])), I(c['sun_col'].shape[1]), source, combined,
        )
        self.raw = ray_program(kernel, s.W, first)
        self.lanes = 16 if s.W == 15 else s.W
        self.kind = (bool(first), bool(curved), int(bundle.nq), int(s.W))
        self.limit = kernel.__dict__.setdefault('_refracted_windows', {}).get(self.kind, FIRST_WINDOW)
        target = kernel.device()[1].get('launch_target_seconds')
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

    def launch(self, begin, end, out, group=None):
        """Rays [begin, end) into out[ray - begin, wavelength, 4]; returns the launch seconds."""
        I, null = np.int32, np.uint64(0)
        if group is None:
            view = (null,) * 5 + (I(0), I(1), I(1))
        else:
            lo, count, table = group
            knots = self.view['knots']
            view = (self.view['label'], self.view['axis'], table, knots['count'], knots['first_row'], I(lo), I(count),
                    I(knots['width']))
        block = 128
        threads = (end - begin) * self.lanes
        args = (np.int64(begin), I(end - begin), self.mode, *self.geometry, *view, *self.medium, out,
                null if self.crossings is None else self.crossings[begin:end])
        metrics = self.kernel.metrics
        metrics['refracted_largest_window'] = max(metrics.get('refracted_largest_window', 0), end - begin)
        return self.kernel.timed_launch('refracted_rays', self.raw, (-(-threads // block),), (block,), args, 0,
                                        end - begin, cum=(0, end - begin))

    def grow(self, seconds):
        if seconds < self.target / 4:
            self.limit = min(LARGEST_WINDOW, self.limit * 4)
        elif seconds < self.target / 2:
            self.limit = min(LARGEST_WINDOW, self.limit * 2)
        elif seconds > self.target:
            self.limit = max(FIRST_WINDOW, self.limit // 2)
        self.kernel._refracted_windows[self.kind] = self.limit


def _view_rays(kernel, bundle, s, field, first, *, table_query=False):
    """First-order or source radiance along curved observer paths."""
    xp = kernel.xp
    rays = _Rays(kernel, bundle, s, field, first, True, False, table_query=table_query)
    values = xp.empty((bundle.rays, s.W, 4), 'f4')
    groups = rays.groups()
    if len(groups) > 1:
        values.fill(0)
    for lo, count, knots in groups:
        if knots is None:  # more classes than one table holds: rays of other classes return at once
            knots = xp.asarray(knot_table(rays.view['knots'], rays.beams, lo, count))
        begin = 0
        while begin < bundle.rays:
            end = min(bundle.rays, begin + rays.limit)
            rays.grow(rays.launch(begin, end, values[begin:end], (lo, count, knots)))
            begin = end
        del knots
    return values


def _direct_rays(kernel, bundle, s, field, phase, values):
    """Direct beam on straight rays, added to the ground-reflected terms of the straight transport."""
    xp = kernel.xp
    rays = _Rays(kernel, bundle, s, field, True, False, True)
    if phase == 2:
        _, _, ground = values
        begin = 0
        while begin < bundle.rays:
            end = min(bundle.rays, begin + rays.limit)
            direct = xp.empty((end - begin, s.W, 4), 'f4')
            rays.grow(rays.launch(begin, end, direct))
            ground[begin:end] += direct
            begin = end
        return None, None, ground
    # phase 0 returns moments and the ground flux; phase 1 (ground cells) the flux only.
    moments, flux, _ = values
    c, dc, arrays = rays.c, rays.dc, bundle.arrays
    project = kernel.fl_project_kernel(s.W, options=compile_options(kernel, s.W, True))
    offsets = np.asarray(kernel.host(arrays['cell_off']), 'i8')
    I, F = np.int32, np.float32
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
        part_m = xp.empty((stop - cell, 4 + kernel.K, s.W), 'f4')
        part_f = xp.empty((stop - cell, s.W), 'f4')
        for start in range(cell, stop, 32):
            n = min(32, stop - start)
            args = (I(n), np.int64(begin), arrays['cell_off'][start:], arrays['targets'][start:], arrays['dirs'],
                    arrays['weights'], dc['aa'], dc['bb'], dc['dd'], buffer, F(c['albedo']),
                    part_m[start - cell:], part_f[start - cell:])
            kernel.timed_launch('refracted_project', project, (n,), (256,), args, 0, n)
        if phase == 0:
            moments[cell:stop] += part_m
        flux[cell:stop] += part_f
        cell = stop
    return moments, flux, None


def launch(kernel, bundle, s, field, first, phase, boundary, *, timed=False, table_query=False):
    curved = getattr(bundle, 'curved_view', False)
    if curved and (phase != 2 or boundary is not None):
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
    if curved:
        try:
            values = _view_rays(kernel, bundle, s, field, first, table_query=table_query)
        except BaseException:
            release_fields(kernel, s)
            raise
        kernel.metrics['launches'] += 1
        kernel.metrics['query_launches'] += 1
        kernel.memory()
        if timed:
            end_event.record()
            end_event.synchronize()
            kernel.cuda_events.append(float(kernel.xp.cuda.get_elapsed_time(begin_event, end_event) / 1000))
        return None, None, values
    # Straight rays: the ordinary transport with the direct beam switched off supplies the
    # ground-reflected first-order terms and any boundary light; the direct beam is added here.
    try:
        ground = kernel.launch(bundle, s, field, first, phase, boundary, False, table_query=table_query,
                               _direct_sun=False)
        result = _direct_rays(kernel, bundle, s, field, phase, ground)
    except BaseException:
        release_fields(kernel, s)
        raise
    kernel.memory()
    if timed:
        end_event.record()
        end_event.synchronize()
        kernel.cuda_events.append(float(kernel.xp.cuda.get_elapsed_time(begin_event, end_event) / 1000))
    if phase != 2:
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
    out = xp.empty((bundle.rays, s.W, 4), 'f4')
    for group in rays.groups():
        if group is not None and group[2] is None:
            group = (*group[:2], xp.asarray(knot_table(rays.view['knots'], rays.beams, *group[:2])))
        rays.launch(0, bundle.rays, out, group)
    return kernel.host(rays.crossings)
