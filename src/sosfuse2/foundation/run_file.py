"""The run file: one JSON document with the settings of a run.

    {"run_file": 1, "settings": {...}, "state": {...}, "execution": {...}, "queue": {...}}

`settings` is the grid and output block, `state` overrides properties of every state, `execution` chooses how the
numbers are computed and `queue` shapes the pipeline. A document without "run_file" is a `settings` block alone.
Command-line options take precedence over the file. docs/ENVIRONMENT.md lists every key.

run_state reads the file before NumPy loads a BLAS library, so this module imports the standard library only.
"""

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERSION = 1
# Set by a queue for its children: the source of every value and the hash of the file the person gave.
SOURCES_ENV = 'SOS_RUN_SOURCES'

KINDS = {
    'bool': ('true or false', lambda v: type(v) is bool),
    'int': ('an integer', lambda v: type(v) is int),
    'number': ('a finite number', lambda v: type(v) in (int, float) and _finite(v)),
    'text': ('a string', lambda v: type(v) is str),
    'names': ('a list of strings', lambda v: isinstance(v, (list, tuple)) and all(type(x) is str for x in v)),
    'count': ('an integer or "auto"', lambda v: type(v) is int or v == 'auto'),
}


def _finite(value, scale=1.0):
    try:
        return math.isfinite(float(value) * scale)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class Key:
    """One execution value: its field in SolverSettings, JSON type, range with the error code, and retired variable."""

    field: str
    kind: str
    code: str
    expected: str
    valid: Callable[[Any], bool]
    # What an empty variable means: the default, an error, or a time limit turned off.
    blank: str = 'default'
    variable: str = ''


def _workers(name):
    return Key(f'preparation.{name.lower()}_workers', 'int', f'E_{name}_WORKERS', 'a positive integer', lambda v: v > 0)


def _switch(path, code, blank='default'):
    return Key(path, 'bool', code, '0 or 1', lambda v: True, blank)


def _device(name, expected='a finite nonnegative number', valid=lambda v: v >= 0, blank='default'):
    return Key('device.' + name, 'number', 'E_DEVICE_PROFILE', expected, valid, blank)


POOLS = ('column_workers', 'sun_workers', 'ground_workers', 'geometry_workers')
EXECUTION: dict[str, Key] = {
    'column_method': Key('columns.main_method', 'text', 'E_COLUMN_METHOD', 'gl24, table-v1 or exact',
                         lambda v: v in ('gl24', 'table-v1', 'exact'), 'error'),
    'sun_method': Key('columns.sun_method', 'text', 'E_SUN_METHOD', 'gl or exact', lambda v: v in ('gl', 'exact')),
    'column_workers': _workers('COLUMN'),
    'sun_workers': _workers('SUN'),
    'ground_workers': _workers('GROUND'),
    'geometry_workers': _workers('GEOMETRY'),
    'host_cache': _switch('preparation.host_cache', 'E_HOST_CACHE'),
    'kernel_flags': Key('transport.flags', 'names', 'E_KERNEL_FLAG', 'a list of flags', lambda v: True),
    'block_size': Key('block_size', 'int', 'E_KERNEL_BLOCK_SIZE', '128 or 256', lambda v: v in (128, 256)),
    'ground_sh': Key('transport.ground_sh', 'int', 'E_GROUND_SH_L', '0, 16, 24 or 32',
                     lambda v: v in (0, 16, 24, 32), 'error', 'SOSFUSE2_GROUND_SH_L'),
    'fmad': _switch('transport.fmad', 'E_STAGE1_FLAG'),
    'fastmath': _switch('transport.fastmath', 'E_STAGE1_FLAG'),
    'deterministic': _switch('transport.deterministic', 'E_DETERMINISTIC', 'error'),
    'ksplit': Key('transport.ksplit', 'int', 'E_KSPLIT_FLAGS', '0, 1, 2 or 3', lambda v: v in (0, 1, 2, 3)),
    'ksplit_fallback': _switch('transport.ksplit_fallback', 'E_KSPLIT_FALLBACK', 'error'),
    'ksplit_aero_mb': Key('transport.ksplit_aero_mb', 'number', 'E_KSPLIT_AERO_MB', 'a finite number of MB',
                          lambda v: _finite(v, 2.0**20)),
    'device_profile': Key('device.profile', 'text', 'E_DEVICE_PROFILE', 'a profile name', lambda v: True),
    'launch_budget_seconds': _device('budget_seconds', blank='off'),
    'launch_target_seconds': _device('target_seconds', blank='off'),
    'launch_pause_ms': _device('pause_ms', blank='error'),
    'launch_cells': Key('device.cells', 'int', 'E_LAUNCH_CELLS', 'a nonnegative integer', lambda v: v >= 0),
    'pool_limit_gib': _device('pool_limit_gib'),
    'field_reserve': _device('field_reserve', 'a finite positive number', lambda v: v > 0),
    'field_reserve_min': _device('field_reserve_min', 'a finite positive number', lambda v: v > 0),
    'anderson_history': Key('anderson_history', 'text', 'E_ANDERSON_HISTORY', 'device or host',
                            lambda v: v in ('device', 'host'), 'error'),
    'rss_gb': Key('rss_gb', 'number', 'E_RSS_ENV', 'a positive number of GB', lambda v: v > 0 and _finite(v, 1e9)),
    'mlx': _switch('mlx.enabled', 'E_MLX'),
    'mlx_tile_samples': Key('mlx.tile_samples', 'int', 'E_MLX_TILE_SAMPLES', 'a positive integer', lambda v: v > 0),
}
VARIABLES = {name: key.variable or 'SOSFUSE2_' + name.upper() for name, key in EXECUTION.items()}

# The rest of the file: values of command-line options. The parser of the command checks their choices and ranges.
OPTIONS = {
    'state': dict(density_profile='text', ozone_profile='text', rayleigh_column='text', stratosphere='text',
                  polarization_model='text'),
    'execution': dict(backend='text', threads='int', max_eval='int', group='int', batch='int', fixed_boxes='bool',
                      geometry_layers='int', keep_geometry='bool'),
    'queue': dict(workers='count', gpu_active='count', persistent='bool', legacy='bool'),
}


def check(name, value, label):
    """Return one execution value after its type and range checks. `label` names it in the message."""
    key = EXECUTION[name]
    _check_kind(key.kind, value, label)
    if not key.valid(value):
        raise ValueError(f'{key.code}: {label} must be {key.expected}, got {value!r}')
    return tuple(value) if key.kind == 'names' else float(value) if key.kind == 'number' else value


def fields(values, group):
    """The given values as constructor arguments of one settings class; `group` is its field in SolverSettings."""
    split = {name: EXECUTION[name].field.rpartition('.') for name in values}
    return {split[name][2]: value for name, value in values.items() if split[name][0] == group}


def _check_kind(kind, value, label):
    expected, matches = KINDS[kind]
    if not matches(value):
        raise ValueError(f'E_RUN_FILE: {label}: expected {expected}')


@dataclass(frozen=True)
class RunFile:
    settings: Any = field(default_factory=dict)
    state: dict = field(default_factory=dict)
    execution: dict = field(default_factory=dict)  # keys of EXECUTION
    options: dict = field(default_factory=dict)  # option values of the `execution` and `queue` sections
    sha256: str | None = None


def sections(document):
    """Split a decoded document into its checked sections."""
    if not isinstance(document, dict) or 'run_file' not in document:
        return RunFile(settings=document)
    if type(document['run_file']) is not int or document['run_file'] != VERSION:
        raise ValueError(f'E_RUN_FILE: run_file must be {VERSION}')
    unknown = set(document) - {'run_file', 'settings', *OPTIONS}
    if unknown:
        raise ValueError(f'E_RUN_FILE: unknown sections {sorted(unknown)}')
    found = dict(state={}, execution={}, options={})
    for section, options in OPTIONS.items():
        values = document.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f'E_RUN_FILE: {section}: expected an object')
        for name, value in values.items():
            label = f'{section}.{name}'
            if name in options:
                _check_kind(options[name], value, label)
                found['state' if section == 'state' else 'options'][name] = value
            elif section == 'execution' and name in EXECUTION:
                found['execution'][name] = check(name, value, label)
            else:
                raise ValueError(f'E_RUN_FILE: unknown key {label}')
    return RunFile(document.get('settings', {}), found['state'], found['execution'], found['options'])


def load(path):
    """Read a run file or a settings block; None gives an empty file."""
    if path is None:
        return RunFile()
    raw = Path(path).read_bytes()
    parts = sections(json.loads(raw))
    return RunFile(parts.settings, parts.state, parts.execution, parts.options, hashlib.sha256(raw).hexdigest())


def polarization_model(file):
    """The aerosol polarization of the file, for a command without the option --polarization-model."""
    model = file.state.get('polarization_model', 'depolarizing')
    if model not in ('depolarizing', 'preserving'):
        raise ValueError(f'E_RUN_FILE: state.polarization_model must be depolarizing or preserving, got {model!r}')
    return model


def settings_sha(settings):
    """Identity of a settings block; spacing and key order do not change it."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- options


class _Untyped:
    pass


def parse_args(parser: argparse.ArgumentParser, argv):
    """Parse a command line over the option values of its --settings-json file.

    The file's values go in front of the typed ones, and argparse keeps the last value of an option. The returned
    options also hold `run_file` and `typed`, the names of the options on the command line. An option the command does
    not have is left in run_file for the command to judge.
    """
    known = {action.dest: action for action in parser._actions if action.option_strings}
    blank = argparse.Namespace(**dict.fromkeys(known, _Untyped))
    typed = {name for name, value in vars(parser.parse_args(argv, blank)).items() if value is not _Untyped}
    a = parser.parse_args(argv)
    try:
        file = load(a.settings_json)
    except (OSError, ValueError) as exc:
        detail = str(exc) if str(exc).startswith('E_') else f'E_RUN_FILE: cannot read --settings-json: {exc}'
        parser.error(detail)
    front = []
    for name, value in {**file.state, **file.options}.items():
        if name not in known:
            continue
        option = '--' + name.replace('_', '-')
        if isinstance(value, bool):
            front.append(option if value else '--no-' + option[2:])
        else:
            front.append(f'{option}={value}')
    if front:
        a = parser.parse_args(front + list(argv))
    a.run_file, a.typed = file, typed
    return a


# ---------------------------------------------------------------- execution values


@dataclass
class Execution:
    """The execution values of one command and where each came from. Unset names keep the engine's default."""

    values: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    retired: tuple = ()  # the retired variables this command read
    file_sha256: str | None = None

    def set(self, name, value, source):
        self.values[name] = check(name, value, name)
        self.sources[name] = source


def _from_text(name, text, variable):
    """The value of a retired variable, or None where an empty text means the default."""
    key = EXECUTION[name]
    word = text.strip()
    if name == 'host_cache':
        return word != '0'
    if key.blank == 'off' and word.lower() in ('', 'none', 'off'):
        return 0.0
    if not word and key.blank == 'default':
        return None
    try:
        if key.kind == 'bool':
            value = {'0': False, '1': True}[word]
        elif key.kind == 'names':
            value = tuple(x for x in word.replace(' ', '').split(',') if x)
        else:
            value = {'int': int, 'number': float, 'text': str}[key.kind](word)
    except (KeyError, ValueError):
        value = None
    if value is None or key.kind == 'number' and not _finite(value) or not key.valid(value):
        raise ValueError(f'{key.code}: {variable} must be {key.expected}, got {text!r}')
    return value


def execution(environ, file=None, options: Mapping[str, Any] | None = None):
    """Combine the run file, the retired variables and the typed options, in rising precedence.

    Removes the retired variables from `environ`, so neither the command nor its children read them again. A variable
    that an option replaces is not checked.
    """
    options = options or {}
    result = Execution(dict(file.execution) if file else {})
    result.sources = dict.fromkeys(result.values, 'file')
    result.file_sha256 = file.sha256 if file else None
    used = []
    for name, variable in VARIABLES.items():
        text = environ.pop(variable, None)
        if text is not None:
            used.append(variable)
        if name in options:
            result.set(name, options[name], 'option')
        elif text is not None:
            result.values.pop(name, None)
            result.sources[name] = 'environment'
            value = _from_text(name, text, variable)
            if value is not None:
                result.values[name] = value
    result.retired = tuple(used)
    return result


def retired_message(names):
    keys = [name for name, variable in VARIABLES.items() if variable in names]
    return ('W_SETTING_RETIRED: ' + ', '.join(names) + ': write ' + ', '.join(keys) + ' in the "execution" section of '
            'the --settings-json file; the variables stop working in the next release')


# ---------------------------------------------------------------- the record of a run


def sources(execution, a=None):
    """Where each value came from. With the options of run_state or a queue, also the sources of their options."""
    found = dict(execution.sources)
    if a is None:
        return found
    file = getattr(a, 'run_file', None) or RunFile()
    typed = getattr(a, 'typed', ())
    for section in ('state', 'execution'):
        given = file.state if section == 'state' else file.options
        for name in OPTIONS[section]:
            # A state file has the say on properties that neither the file nor an option gives.
            default = 'state' if section == 'state' and name != 'polarization_model' else 'default'
            found[name] = 'option' if name in typed else 'file' if name in given else default
    if getattr(a, 'backend_auto', False):
        found['backend'] = 'derived'
    return found


def write(path, a, execution):
    """Write the resolved run of a queue for its children: one file, read the same way as one a person wrote."""
    def given(names):
        return {name: getattr(a, name) for name in names if getattr(a, name, None) is not None}

    document = dict(run_file=VERSION, settings=a.run_file.settings, state=given(OPTIONS['state']),
                    execution={**execution.values, **given(OPTIONS['execution'])})
    Path(path).write_text(json.dumps(document, indent=2) + '\n')


def is_typed(a, name):
    """Whether an option was on the command line. Options parsed without parse_args count when they have a value."""
    return name in a.typed if hasattr(a, 'typed') else getattr(a, name) is not None


def inherited(a, execution):
    """The text of SOURCES_ENV that a queue gives its children."""
    file = getattr(a, 'run_file', None) or RunFile()
    return json.dumps(dict(file_sha256=file.sha256, sources=sources(execution, a)))


def record(environ, execution, settings, a=None):
    """The `run_inputs` block of meta.json: the resolved values with their sources, outside the signature."""
    file = getattr(a, 'run_file', None) or RunFile()
    known = dict(file_sha256=execution.file_sha256, sources=sources(execution, a))
    if environ.get(SOURCES_ENV):
        known = json.loads(environ[SOURCES_ENV])

    def entry(name, value):
        return dict(value=value, source=known['sources'].get(name, 'default'))

    result: dict[str, Any] = dict(version=1, file_sha256=known['file_sha256'],
                                  execution={name: entry(name, settings.execution_value(name)) for name in EXECUTION})
    if a is not None:
        result['settings_from_file'] = sorted(file.settings) if isinstance(file.settings, dict) else []
        result['state'] = {name: entry(name, getattr(a, name, None)) for name in OPTIONS['state']}
        result['execution'].update((name, entry(name, getattr(a, name, None))) for name in OPTIONS['execution'])
    return result
