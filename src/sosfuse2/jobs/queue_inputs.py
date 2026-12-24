"""Selection and replay of the input states of a GPU queue.

Planning records the exact bytes read for states, their immediate parent and
the grid settings. Replay checks those inputs and the complete assignment of
states before picking one GPU's list. Neither step imports a GPU backend.
"""

import argparse
import hashlib
import json
import re
from types import SimpleNamespace

from ..atmosphere import density_options
from ..foundation import run_file
from ..solve import configuration

PLAN_VERSION = 2
# State overrides recorded in plans and forwarded to every process in a queue.
QUEUE_OPTIONS = ('stratosphere', *density_options.DEFAULTS)
# State IDs become work directories and log names. The service has a separate log.
# Execution values that the cache survey of a plan depends on.
SURVEY_VALUES = ('column_method', 'sun_method', 'host_cache')
_SAFE_ID = re.compile(r'(?!(?i:GPU_SERVICE)\Z)[A-Za-z0-9_-]+\Z')
_BAD_LISTS = 'E_PIPELINE_PLAN: GPU lists must hold every planned runnable state exactly once, one list per GPU'


def add_queue_profiles(parser):
    """The scheduling command and its planner override the same state properties."""
    parser.add_argument(
        '--stratosphere',
        choices=('on',),
        help='explicitly enable the stratospheric layer of the states. Default honors state.stratosphere.status',
    )
    density_options.add_arguments(parser, help_text='overrides the density block of every state, as in run_state')


def _valid_ids(ids):
    return (
        isinstance(ids, list)
        and all(isinstance(name, str) and _SAFE_ID.fullmatch(name) for name in ids)
        and len(set(ids)) == len(ids)
    )


def queue_ids(text):
    ids = text.split(',')
    if not _valid_ids(ids):
        raise ValueError('E_PIPELINE_IDS: nonempty, unique safe IDs required')
    return ids


def queue_states(path, ids):
    """Look up an explicit list without importing the solver or selecting a device."""
    try:
        all_states = configuration.read_states(path, include_parent=True)
        runnable = configuration.runnable_by_id(all_states)
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError('E_PIPELINE_STATES_INPUT: invalid states or parent input') from exc
    selected = []
    for identifier in ids:
        matches = runnable.get(identifier, ())
        if len(matches) != 1:
            raise ValueError('E_PIPELINE_STATE_ID: exactly one runnable state required for ' + identifier)
        selected.append(matches[0])
    return selected


def _state_files(path, *, expected=None):
    """Hash and decode a single read per input, checking stale bytes before parsing JSON."""
    files: dict[str, str | None] = dict(parent=None, parent_sha256=None)

    def read_json(source):
        raw = source.read_bytes()
        primary = source == path
        key = 'states_sha256' if primary else 'parent_sha256'
        files[key] = hashlib.sha256(raw).hexdigest()
        if expected is not None and files[key] != expected.get(key):
            which = '--states' if primary else 'parent states file'
            raise ValueError(f'E_PIPELINE_PLAN_STALE: {which} differs from the planned states file')
        doc = json.loads(raw)
        if primary:
            files['parent'] = doc.get('parent')
        return doc

    try:
        states = configuration.read_states(path, include_parent=True, read_json=read_json)
        return configuration.runnable_by_id(states), files
    except (KeyError, TypeError, AttributeError) as exc:
        code = 'E_PIPELINE_STATES_INPUT' if expected is not None else 'E_PLAN_STATES'
        raise ValueError(f'{code}: invalid states or parent input') from exc


def profile_options(args):
    return {key: getattr(args, key) for key in QUEUE_OPTIONS}


def planning_states(args, settings):
    """Return solver settings, ordered IDs, effective states and the input hashes for a full-grid plan."""
    options = SimpleNamespace(reduced=False, settings_json=args.settings_json, **profile_options(args))
    options.polarization_model = run_file.polarization_model(args.run_file)
    cfg = configuration.settings_for(options, read_json=lambda _: args.run_file.settings, settings=settings)
    runnable, files = _state_files(args.states)
    files['settings_sha256'] = run_file.settings_sha(args.run_file.settings)
    ids = args.ids.split(',') if args.ids else list(runnable)
    if not ids or not _valid_ids(ids) or any(len(runnable.get(i, ())) != 1 for i in ids):
        raise ValueError('E_PLAN_IDS: unique ids of exactly one runnable state each required')
    states = [configuration.effective_state(runnable[i][0], options) for i in ids]
    configuration.check_queue_transport(cfg, states, persistent=True, gpu_lock=True)
    return cfg, ids, states, files


def _read_plan(path):
    try:
        plan = json.loads(path.read_text())
        inputs, rows = plan['inputs'], plan['gpus']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError('E_PIPELINE_PLAN: unreadable plan') from exc
    if type(plan.get('version')) is not int or plan['version'] != PLAN_VERSION:
        raise ValueError(f'E_PIPELINE_PLAN: version {PLAN_VERSION} required')
    if not isinstance(inputs, dict) or not isinstance(inputs.get('options', {}), dict):
        raise ValueError('E_PIPELINE_PLAN: invalid plan inputs')
    if not isinstance(inputs.get('ids_explicit', False), bool) or not isinstance(inputs.get('reduced', False), bool):
        raise ValueError('E_PIPELINE_PLAN: ids_explicit and reduced must be boolean')
    if type(inputs.get('geometry_layers')) is not int:
        raise ValueError('E_PIPELINE_PLAN: geometry_layers must be an integer')
    if not isinstance(rows, list) or not _valid_ids(inputs.get('ids')):
        raise ValueError(_BAD_LISTS)
    by_gpu = {}
    for row in rows:
        if not isinstance(row, dict) or not _valid_ids(row.get('ids')):
            raise ValueError(_BAD_LISTS)
        device = row.get('gpu')
        if type(device) is not int or device < 0 or device in by_gpu:
            raise ValueError(_BAD_LISTS)
        by_gpu[device] = row['ids']
    every = [name for ids in by_gpu.values() for name in ids]
    if len(every) != len(inputs['ids']) or set(every) != set(inputs['ids']):
        raise ValueError(_BAD_LISTS)
    resources = plan.get('resources')
    pools = resources.get('pools') if isinstance(resources, dict) else None
    if not isinstance(pools, dict) or any(
        type(n) is not int or n < 1 for n in (resources.get('workers'), *(pools.get(name) for name in run_file.POOLS))
    ):
        raise ValueError('E_PIPELINE_PLAN: positive worker counts required in resources')
    return inputs, by_gpu, dict(workers=resources['workers'], pools={name: pools[name] for name in run_file.POOLS})


def _check_options(args, inputs):
    """Reject changes to the grid and to the optical overrides which determine cache groups."""
    changed = [key for key, value in profile_options(args).items() if value != inputs.get('options', {}).get(key)]
    if run_file.settings_sha(args.run_file.settings) != inputs.get('settings_sha256'):
        changed.append('settings_sha256')
    if bool(args.reduced) != inputs.get('reduced', False):
        changed.append('reduced')
    changed += [name for name in SURVEY_VALUES if args.solver.execution_value(name) != inputs.get(name)]
    if args.polarization_model != inputs.get('polarization_model'):
        changed.append('polarization_model')
    if args.geometry_layers != inputs.get('geometry_layers'):
        changed.append('geometry_layers')
    if changed:
        raise ValueError('E_PIPELINE_PLAN_STALE: run arguments differ from the plan: ' + ','.join(sorted(changed)))


def resolve_plan(args):
    """Return the options with --ids set to the selected GPU list, in order, after checking the entire plan."""
    if args.plan is None:
        if not args.ids:
            raise ValueError('E_PIPELINE_ARGUMENTS: --ids or --plan required')
        return args
    if args.ids:
        raise ValueError('E_PIPELINE_PLAN: --ids and --plan are exclusive')
    inputs, by_gpu, resources = _read_plan(args.plan)
    ids = by_gpu.get(args.plan_gpu)
    if not ids:
        raise ValueError('E_PIPELINE_PLAN: nonempty list for --plan-gpu required')
    runnable, _ = _state_files(args.states, expected=inputs)
    _check_options(args, inputs)
    planned = inputs['ids']
    if any(len(runnable.get(name, ())) != 1 for name in planned):
        raise ValueError(_BAD_LISTS)
    if not inputs.get('ids_explicit') and set(planned) != set(runnable):
        raise ValueError(_BAD_LISTS)
    return argparse.Namespace(**{**vars(args), 'ids': ','.join(ids), 'plan_resources': resources})
