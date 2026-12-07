"""CUDA direct-beam and curved observer rays: one launch covers a window of rays at every wavelength."""

import gc

import numpy as np

from ..backends.sh_layout import FastTransport, combined_coefficients, kernel_source
from ..foundation import dependencies, paths
from ..rays.observer_refraction import ObserverPath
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
    """Take the field table of this solver off the device; the next first-order launch loads it again."""
    kernel.device_constants.pop((id(s), FIELD_TABLE), None)


def _groups(values, tolerance):
    """Labels of values that lie within the tolerance above the smallest value of their group."""
    order = np.argsort(values, kind='stable')
    ordered = values[order]
    label = np.empty(len(values), np.int64)
    start = group = 0
    while start < len(ordered):
        stop = int(np.searchsorted(ordered, ordered[start] + tolerance, side='right'))
        label[order[start:stop]] = group
        start, group = stop, group + 1
    return label


def view_classes(bundle):
    """Rays with the same start radius and zenith cosine share one view path at each wavelength.

    A ray that starts on the tangent limit of the path formulas never shares with one that does not.
    Returns the class of every ray, one member ray of each class, the unit rotation axes, and the
    start and direction of every ray.
    """
    coords = bundle.host_coordinates
    offsets = np.asarray(coords['cell_off'], 'i8')
    starts = np.repeat(np.asarray(coords['starts'], 'f8'), np.diff(offsets), axis=0)
    d = np.asarray(coords['dirs'], 'f8')[: len(starts)]
    radius = np.linalg.norm(starts, axis=1)
    up = starts / radius[:, None]
    cosine = np.einsum('ni,ni->n', up, d)
    if (cosine < -1e-10).any():
        raise ValueError('E_REFRACTION_VIEW: expected an outward sky direction')
    cosine = np.maximum(cosine, 0)
    axis = np.cross(up, d)
    length = np.linalg.norm(axis, axis=1)
    axis = np.divide(axis, length[:, None], out=np.zeros_like(axis), where=length[:, None] > 1e-14)
    key = np.column_stack((_groups(radius, RADIUS_TOLERANCE), cosine > TANGENT_COSINE, _groups(cosine, COSINE_TOLERANCE)))
    _, members, label = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return label.reshape(-1).astype('i4'), members, axis.astype('f4'), starts, d


def view_tables(kernel, bundle, tables, beams):
    """Classes and rotation axes of the rays and the description of the knot tables of the classes.

    Knot k >= 1 of a class is the height row first_row + k of the solar table; knot_table() makes the
    values for a range of classes.
    """
    xp = kernel.xp
    held = bundle.__dict__.get('_refracted_view')
    if held is not None and held['key'] == tables['key']:
        return held
    label, members, axis, starts, d = view_classes(bundle)
    radius = np.linalg.norm(starts[members], axis=1)
    cosine = np.maximum(np.einsum('ni,ni->n', starts[members] / radius[:, None], d[members]), 0)
    # Another bundle with the same view classes (a table at the next solar elevation) reuses the knots.
    knots = next((v for v in _VIEWS.get(tables['key'], ()) if len(v['radius']) == len(radius)
                  and np.abs(v['radius'] - radius).max() <= RADIUS_TOLERANCE
                  and np.abs(v['cosine'] - cosine).max() <= COSINE_TOLERANCE
                  and np.array_equal(v['cosine'] > TANGENT_COSINE, cosine > TANGENT_COSINE)), None)
    if knots is None:
        height = next(iter(beams)).height
        first_row = np.searchsorted(height, np.clip(radius - R, 0, height[-1]) + 1e-9, side='right') - 1
        count = len(height) - first_row
        knots = dict(
            classes=len(members), width=int(count.max()), radius=radius, cosine=cosine,
            start=starts[members], direction=d[members],
            count=xp.asarray(count.astype('i4')), first_row=xp.asarray(first_row.astype('i4')),
        )
        _VIEWS[tables['key']] = [*_VIEWS.get(tables['key'], ())[-1:], knots]  # the latest two sets of classes
    held = dict(key=tables['key'], label=xp.asarray(label), axis=xp.asarray(axis), knots=knots)
    bundle._refracted_view = held
    return held


def knot_table(knots, beams, lo, count):
    """Knots [t, arc shift, turn, stretch, index] of the classes lo .. lo + count - 1 at every distinct
    wavelength table: single precision [table, class, knot, 5]. One path is alive at a time."""
    beams = list(dict.fromkeys(beams))
    out = np.zeros((len(beams), count, knots['width'], 5), 'f4')
    for row, beam in zip(out, beams):
        for k in range(count):
            path = ObserverPath(knots['start'][lo + k], knots['direction'][lo + k], None, beam)
            row[k, : len(path.t)] = np.column_stack((path.t, path.arc_shift, path.turn, path.stretch, path.n))
    return out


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

    def __init__(self, kernel, bundle, s, field, first, curved, direct_only):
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
        if c.get('sh_combine') and not first:
            combined = combined_coefficients(source, c, kernel.L, xp, skip_thin=c['sh_combine_skip'])
        profile = c.get('density_optics', {})
        layer = c.get('strato_profile', {})
        aer2 = dc['sun_h'][len(c['sun_h']):] if 'aer2' in c else null
        a = bundle.arrays
        self.geometry = (a['cell_off'], I(bundle.cells), a['starts'], a['targets'], a['dirs'], a['ray_geometry'],
                         a['edge_off'], a['edges'], a['lower'])
        self.view = view_tables(kernel, bundle, tables, c['solar_beams']) if curved else None
        self.mode = I(int(curved) + 2 * int(direct_only))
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


def _view_rays(kernel, bundle, s, field, first):
    """First-order or source radiance along curved observer paths."""
    xp = kernel.xp
    rays = _Rays(kernel, bundle, s, field, first, True, False)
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
            values = _view_rays(kernel, bundle, s, field, first)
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
