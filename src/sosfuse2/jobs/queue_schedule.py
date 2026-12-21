"""Estimate cold work and order the states of a multi-GPU plan.

The planner supplies the dependencies and cache hits. Scheduling assigns
each missing item to a state once, charges only that state for building
it, and balances the GPU lists. Equal scores preserve input order.
"""

import copy
import json
import sys

# Ray counts of the full grid used to measure the rates below.
FULL_MAIN_RAYS = 9_586_008
FULL_GROUND_RAYS = 404_496

# Serial seconds of one cold item.  None = not measured: counted as 0 in the totals and listed as unmeasured.
COST_PROFILES = {
    'split': dict(
        strato_column_seconds_per_ray=118.0 / (FULL_MAIN_RAYS + FULL_GROUND_RAYS),
        density_column_seconds_per_ray=21.0 / FULL_MAIN_RAYS,
        attach_miss_seconds=51.3,
        host_sun02_seconds=None,
        host_ground_seconds=None,
        aerosol_column_seconds=None,
        geometry_build_seconds=None,
        state_seconds=dict(strato=2006.0, off=1030.0),
        sources=dict(
            strato_column='stratosphere columns about 118 s; rays 9,586,008 main + 404,496 ground',
            density_column='same profile: density column correction about 21 s; taken as the '
            'main-bundle correction (guess: the profile does not name the code path)',
            attach_miss='center 19 km, sigma 3 km, tau 0.01, aod 0.15, g 0.65: attach_cache miss 51.3 s',
            state='Mean solve time by stratosphere setting, used to balance workers.',
        ),
    ),
    'cuda': dict(
        strato_column_seconds_per_ray=145.0 / FULL_MAIN_RAYS,
        density_column_seconds_per_ray=9.9 / 450000,
        attach_miss_seconds=77.9,
        host_sun02_seconds=None,
        host_ground_seconds=None,
        aerosol_column_seconds=None,
        geometry_build_seconds=None,
        state_seconds=dict(strato=52.0, off=82.8),
        sources=dict(
            strato_column='CUDA measurement, center 22 km, sigma 5 km, tau 0.005, aod 0.15: column_cache miss 145.0 s, 9,586,008 rays',
            density_column='same log: density column_cache miss 9.9 s for a 450,000-ray table bundle',
            attach_miss='same log: attach_cache miss 77.9 s',
            state='12 stratosphere states in 10 min 24 s (52 s each, overlapped), '
            '5 stratosphere-off states in 6 min 54 s; used only to balance GPUs',
        ),
    ),
    'mac': dict(
        strato_column_seconds_per_ray=39.60 / FULL_MAIN_RAYS,
        density_column_seconds_per_ray=55.68 / FULL_MAIN_RAYS,
        attach_miss_seconds=None,
        host_sun02_seconds=None,
        host_ground_seconds=None,
        aerosol_column_seconds=None,
        geometry_build_seconds=None,
        state_seconds=dict(strato=1.0, off=1.0),
        sources=dict(
            strato_column='serial column-parallel measurement, 9,586,008 rays',
            density_column='same file: fused density_end_columns serial, 9,586,008 rays (the host-cache endpoint02 '
            'path runs the same per-chunk correction)',
            state='no GPU on this host: equal weights',
        ),
    ),
}


# Column-build speed-up by SOSFUSE2_COLUMN_WORKERS, the lowest of the three kinds measured with the full grid on macOS
# (measured during development): strato 1.94/3.36/4.72, density 1.96/3.52/4.98,
# endpoint02 3.50/5.02 at 2/4/8.  Linear between points; held at the 8-worker value above 8 (not measured).
SPEEDUP = ((1, 1.0), (2, 1.94), (4, 3.36), (8, 4.72))
PARALLEL_KINDS = ('column', 'host_endpoint02')  # items the column workers divide; the others stay serial


def speedup(workers):
    """Interpolate measured column speed-ups, clamping above the largest worker count."""
    if workers < 1:
        raise ValueError('E_PLAN_ARGUMENTS: positive --column-workers required')
    lower_workers, lower_speed = SPEEDUP[0]
    for upper_workers, upper_speed in SPEEDUP[1:]:
        if workers < upper_workers:
            return lower_speed + (upper_speed - lower_speed) * (workers - lower_workers) / (
                upper_workers - lower_workers
            )
        lower_workers, lower_speed = upper_workers, upper_speed
    return lower_speed


def _check_seconds(name, value):
    # A JSON integer can be larger than a finite floating-point estimate.
    if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
        raise ValueError(f'E_PLAN_COSTS: {name} must be a finite nonnegative number')


def cost_profile(a):
    """Merge partial overrides. Only the cold-item estimates can be unmeasured (null)."""
    values = copy.deepcopy(COST_PROFILES[a.cost_profile])
    if a.costs is None:
        return values
    try:
        extra = json.loads(a.costs.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'E_PLAN_COSTS: cannot read --costs: {exc}') from exc
    if not isinstance(extra, dict) or set(extra) - set(values):
        raise ValueError('E_PLAN_COSTS: unknown cost fields')
    for name, value in extra.items():
        if name == 'state_seconds':
            if not isinstance(value, dict) or set(value) - set(values[name]):
                raise ValueError('E_PLAN_COSTS: state_seconds accepts strato and off')
            for mode, seconds in value.items():
                _check_seconds(f'{name}.{mode}', seconds)
            values[name].update(value)
        elif name == 'sources':
            if not isinstance(value, dict):
                raise ValueError('E_PLAN_COSTS: sources must be an object')
            values[name] = value
        else:
            if value is not None:
                _check_seconds(name, value)
            values[name] = value
    values['sources']['override'] = str(a.costs)
    return values


def _wall_seconds(item, column_speedup):
    factor = column_speedup if item['kind'] in PARALLEL_KINDS else 1.0
    return (item['cost_seconds'] or 0.0) / factor


def _representatives(rows, items, weights):
    """Give each missing item to the first selected state that needs it."""
    uncovered = set(weights)
    reps = []
    owner = {}

    def gain(row):
        missing = [i for i in row['items'] if i in uncovered]
        # A free item still needs a builder. max() keeps input order on ties.
        return bool(missing), sum(weights[i] for i in missing)

    while uncovered:
        best = max(rows, key=gain)
        new = uncovered.intersection(best['items'])
        if not new:
            raise ValueError('E_PLAN_ITEMS: a missing cache item has no dependent state')
        reps.append(best)
        for iid in new:
            owner[iid] = best['id']
        uncovered.difference_update(new)
    for iid, item in items.items():
        item['owner'] = owner.get(iid)
    return reps


def _estimate_state(row, items, costs, column_speedup):
    missing = [i for i in row['items'] if not items[i]['hit']]
    own = [items[i] for i in missing if items[i]['owner'] == row['id']]
    row['missing'] = missing
    row['cold_cpu_seconds'] = sum(it['cost_seconds'] or 0.0 for it in own)
    row['cold_seconds'] = sum(_wall_seconds(it, column_speedup) for it in own)
    row['role'] = 'representative' if own else 'member' if missing else 'warm'
    waiting = {items[i]['owner'] for i in missing}
    row['waits_for'] = sorted(waiting - {None, row['id']})
    mode = 'strato' if row['strato'] else 'off'
    base = costs['state_seconds'][mode]
    row['est_seconds'] = base + row['cold_seconds']
    row['est_basis'] = (
        'state_seconds[%s] %.4g + own cold wall %.4g s (serial %.4g s; column and endpoint02 items / '
        'speed-up %.3g of the column workers)'
        % (mode, base, row['cold_seconds'], row['cold_cpu_seconds'], column_speedup)
    )


def order(rows, items, costs, gpus, workers, column_speedup):
    """Select builders, estimate their costs, then balance GPU queues by wall time."""
    # Unmeasured work gets a small scheduling weight but contributes no measured seconds.
    weights = {
        iid: item['cost_seconds'] if item['cost_seconds'] is not None else 1.0
        for iid, item in items.items()
        if not item['hit']
    }
    reps = _representatives(rows, items, weights)
    for row in rows:
        _estimate_state(row, items, costs, column_speedup)

    lists = [dict(gpu=k, ids=[], est_seconds=0.0) for k in range(gpus)]

    def place(row):
        gpu = min(lists, key=lambda g: (g['est_seconds'], g['gpu']))
        gpu['ids'].append(row['id'])
        gpu['est_seconds'] += row['est_seconds']

    def wait_cost(row):
        return sum(weights[i] for i in row['missing']), -row['est_seconds']

    warm = (row for row in rows if row['role'] == 'warm')
    members = (row for row in rows if row['role'] == 'member')
    for row in sorted(reps, key=lambda r: -r['cold_seconds']):
        place(row)
    for row in sorted(warm, key=lambda r: -r['est_seconds']):
        place(row)
    # Members waiting on the least cold work go first. Equal keys retain input order.
    for row in sorted(members, key=wait_cost):
        place(row)

    by_id = {r['id']: r for r in rows}
    for g in lists:
        g['first_wave'] = g['ids'][:workers]
        g['expected_waits'] = [
            dict(id=i, waits_for=by_id[i]['waits_for']) for i in g['first_wave'] if by_id[i]['role'] == 'member'
        ]
    return lists


def cold_costs(items, column_speedup):
    """A cache miss shared across states contributes to the total only once."""
    by_kind = {}
    wall = 0.0
    unmeasured = []
    for iid, item in items.items():
        if item['hit']:
            continue
        kind = item['kind']
        by_kind[kind] = by_kind.get(kind, 0.0) + (item['cost_seconds'] or 0.0)
        wall += _wall_seconds(item, column_speedup)
        if item['cost_seconds'] is None:
            unmeasured.append(iid)
    return dict(
        total_known=sum(by_kind.values()),
        by_kind=by_kind,
        wall_known_with_column_workers=wall,
        unmeasured_items=unmeasured,
    )
