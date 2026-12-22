"""Device profile: per-machine launch budget and launch splitting (backends/configs/devices.json).

Each profile sets a kernel launch budget and optional launch splitting.
The budgets live in backends/configs/devices.json.

Selection order: SOSFUSE2_DEVICE_PROFILE, else the CUDA device name against each profile's gpu_names,
else 'cuda' for an unmatched CUDA device and 'mac' without CUDA. The 'split' profile divides work across launches
to fit a short launch time limit.
Single fields can be overridden by SOSFUSE2_LAUNCH_BUDGET_SECONDS, SOSFUSE2_LAUNCH_TARGET_SECONDS ('0' or '' = off),
SOSFUSE2_LAUNCH_CELLS (fixed cells per launch, disables the adaptive split) and SOSFUSE2_LAUNCH_PAUSE_MS.
"""

import json
import math
import os
from collections.abc import Collection

from ..foundation import paths

CONFIG = paths.CONFIGS / 'devices.json'


def _number(name, value, allow_none=True):
    if value is None or (isinstance(value, str) and value.strip().lower() in ('', 'none', 'off', '0')):
        if allow_none:
            return None
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'E_DEVICE_PROFILE: invalid {name}={value!r}') from exc
    if not math.isfinite(out) or out < 0:
        raise ValueError(f'E_DEVICE_PROFILE: invalid {name}={value!r}')
    return None if allow_none and out == 0 else out


def launch_seconds(name: str, value: str | None) -> float | None:
    # Missing uses the profile. An explicit zero, blank, 'none' or 'off' disables the limit.
    return None if value is None else _number(name, value) or 0.0


def launch_pause(value: str | None) -> float | None:
    if value is None:
        return None
    return _number('SOSFUSE2_LAUNCH_PAUSE_MS', value, allow_none=False)


def pool_limit_gib(text: str) -> float | None:
    value = text.strip()
    return _number('SOSFUSE2_POOL_LIMIT_GIB', value, allow_none=False) if value else None


def profiles():
    data = json.loads(CONFIG.read_text())
    if data.get('schema') != 1 or not isinstance(data.get('profiles'), dict):
        raise ValueError('E_DEVICE_PROFILE: backends/configs/devices.json schema 1 required')
    return data['profiles']


def parse_profile(text: str, table: Collection[str] | None = None) -> str | None:
    forced = text.strip()
    if not forced:
        return None
    if table is None:
        table = profiles()
    if forced not in table:
        raise ValueError(f'E_DEVICE_PROFILE: unknown SOSFUSE2_DEVICE_PROFILE={forced!r}; choose {sorted(table)}')
    return forced


def parse_cells(text: str) -> int | None:
    cells = text.strip()
    if not cells:
        return None
    if not (cells.isascii() and cells.isdigit()):  # isdigit() alone also accepts superscript digits
        raise ValueError('E_LAUNCH_CELLS: SOSFUSE2_LAUNCH_CELLS must be a non-negative integer')
    return int(cells)


def select(device_name=None, device=None):
    """Return (name, profile dict with overrides applied, reason)."""
    table = profiles()
    if device is None:
        # Until callers pass settings.
        env = os.environ
        forced = parse_profile(env.get('SOSFUSE2_DEVICE_PROFILE', ''), table)
        budget = launch_seconds('SOSFUSE2_LAUNCH_BUDGET_SECONDS', env.get('SOSFUSE2_LAUNCH_BUDGET_SECONDS'))
        target = launch_seconds('SOSFUSE2_LAUNCH_TARGET_SECONDS', env.get('SOSFUSE2_LAUNCH_TARGET_SECONDS'))
        pause = launch_pause(env.get('SOSFUSE2_LAUNCH_PAUSE_MS'))
        cells = parse_cells(env.get('SOSFUSE2_LAUNCH_CELLS', ''))
    else:
        forced = device.profile
        budget, target, pause, cells = device.budget, device.target, device.pause, device.cells
    if forced:
        name, reason = forced, 'env SOSFUSE2_DEVICE_PROFILE'
    elif device_name is None:
        name, reason = 'mac', 'no CUDA device'
    else:
        name = next((k for k, v in table.items() if device_name in v.get('gpu_names', ())), 'cuda')
        reason = f'CUDA device {device_name!r}' + ('' if name != 'cuda' else ' (unlisted device, using default cuda profile)')
    p = dict(table[name])
    if budget is not None:
        p['launch_budget_seconds'] = budget
    if target is not None:
        p['launch_target_seconds'] = target
    if pause is not None:
        p['launch_pause_ms'] = pause
    p['launch_cells_fixed'] = cells
    for key in ('launch_budget_seconds', 'launch_target_seconds'):
        p[key] = _number(key, p.get(key))
    if (
        p['launch_target_seconds'] is not None
        and p['launch_budget_seconds'] is not None
        and p['launch_target_seconds'] > p['launch_budget_seconds']
    ):
        raise ValueError('E_DEVICE_PROFILE: launch_target_seconds exceeds launch_budget_seconds')
    p['launch_cells_initial'] = int(p.get('launch_cells_initial') or 0)
    p['launch_pause_ms'] = float(p.get('launch_pause_ms') or 0)
    return name, p, reason


def cuda_device_name(xp):
    runtime = getattr(getattr(xp, 'cuda', None), 'runtime', None)
    if runtime is None:  # host-only test doubles (FakeXP): no device, no profile limits
        return None
    props = runtime.getDeviceProperties(runtime.getDevice())
    name = props.get('name', b'')
    return name.decode() if isinstance(name, bytes) else str(name)


def pool_limit_bytes(free, device=None, *, limit_text=None):
    """Cap for the CuPy default memory pool, in bytes: the free device memory minus 1 GiB, or SOSFUSE2_POOL_LIMIT_GIB
    (GiB, a positive number) when that is smaller. Up to 1.3.4 the cap was min(20 GiB, free - 1 GiB) at every site, which
    refused a state that needed more than 20 GiB on any card (E_PERSISTENT_VRAM_ADMISSION, for example, a 24 GB state despite sufficient free memory)."""
    room = int(free) - 1024**3
    if device is None:
        # Until callers pass settings.
        limit_text = os.environ.get('SOSFUSE2_POOL_LIMIT_GIB', '').strip()
        gib = pool_limit_gib(limit_text)
    else:
        gib = device.pool_limit
    if gib is None:
        return room
    if gib * 1024**3 >= room:  # float compare first: a huge value would overflow int()
        return room
    limit = int(gib * 1024**3)
    if limit < 1:  # set_limit(size=0) removes the limit in CuPy, the opposite of what was asked
        value = limit_text if limit_text is not None else str(gib)
        raise ValueError(f'E_DEVICE_PROFILE: invalid SOSFUSE2_POOL_LIMIT_GIB={value!r}')
    return limit


def parse_reserve(name: str, text: str) -> float | None:
    value = text.strip()
    if not value:
        return None
    factor = _number(name, value, allow_none=False)
    if factor <= 0:
        raise ValueError(f'E_DEVICE_PROFILE: invalid {name}={value!r}')
    return factor


def field_reserve_factors(device):
    """Requested field reserve and optional lower bound for a lone state's admission."""
    requested = device.field_reserve
    minimum = device.field_reserve_min
    if minimum is not None and minimum > requested:
        raise ValueError('E_DEVICE_PROFILE: SOSFUSE2_FIELD_RESERVE_MIN exceeds SOSFUSE2_FIELD_RESERVE')
    return requested, minimum


def reserved_field_bytes(field_bytes, factor=30):
    """Reserve whole bytes for a state's source fields, using integer arithmetic for the default."""
    size = factor * int(field_bytes)
    if isinstance(size, float) and not math.isfinite(size):
        raise ValueError(f'E_DEVICE_PROFILE: invalid SOSFUSE2_FIELD_RESERVE={factor!r}')
    return int(size)


def smi_device_name():
    """Visible GPU name from nvidia-smi without initializing CUDA (CPU-side workers); None if unavailable."""
    import subprocess

    dev = (os.environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    try:
        out = (
            subprocess.run(
                ['nvidia-smi', '-i', dev, '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            .stdout.strip()
            .splitlines()
        )
        return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def first_light_split_error(flags, strato, profile_name, profile):
    """Reject first-light configurations unable to split below one cell on guarded devices."""
    if not profile.get('requires_split'):
        return None
    from .flags import resolve_config

    if resolve_config(flags).split_first:
        return None
    return (
        f'E_LAUNCH_BUDGET_CONFIG: the {profile_name} profile needs first light split below one cell; '
        'the instrumentation role uses unsplit transport. Not launched.'
    )


def apply_pool_limit(xp, device=None, *, limit_text=None):
    """Apply the memory pool ceiling and return (limit, driver_free), in bytes."""
    pool = xp.get_default_memory_pool()
    driver_free, _ = xp.cuda.runtime.memGetInfo()
    pool_free = pool.free_bytes()
    free = driver_free + pool_free
    required = 4 * 1024**3
    if free < required:
        raise RuntimeError(
            f'E_VRAM_FREE: need at least 4 GiB free (free_bytes={free}, required_bytes={required}, '
            f'driver_free_bytes={driver_free}, pool_free_bytes={pool_free})'
        )
    # set_limit caps the whole pool, including live allocations such as resident geometry.
    limit = pool_limit_bytes(free + pool.used_bytes(), device, limit_text=limit_text)
    pool.set_limit(size=limit)
    return limit, driver_free


def vram_pool_api(xp):
    """Resolve the tracing API on the installed CUDA backend after acquiring the device."""
    pool = xp.get_default_memory_pool()
    return pool, xp.cuda.MemoryHook, xp.cuda.memory.OutOfMemoryError
