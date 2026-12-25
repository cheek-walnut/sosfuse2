"""How many states, processes and threads one queue may use on this host.

The counts follow the cores, memory and GPU memory read right now. Nothing here starts a process
other than nvidia-smi, and the controller never initializes CUDA.
"""

import math
import os
import subprocess
import sys

from ..backends.vram_budget import KSPLIT_STATE_VRAM_GB
from ..foundation.host_limits import default_workers, small_host, usable_ram_gb
from ..foundation.run_file import POOLS

CORES_LEFT_FREE = 4  # for the resident GPU service, the queue, telemetry and the OS
WORKER_RSS_GB = 3.0
RAM_SHARE = 0.8
VRAM_SHARE = 0.85  # of the GPU memory free at queue start; the rest for the context, LUTs and fragmentation


def cpu_budget():
    if sys.platform == 'darwin':
        return min(4, os.cpu_count() or 1)
    if sys.platform == 'linux':
        return default_workers()
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def gpu_memory(environ):
    """(name, free GiB) of the visible GPU from nvidia-smi; the controller never initializes CUDA itself."""
    dev = (environ.get('CUDA_VISIBLE_DEVICES') or '0').split(',')[0]
    try:
        out = (
            subprocess.run(
                ['nvidia-smi', '-i', dev, '--query-gpu=name,memory.free', '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        name, free = [x.strip() for x in out.rsplit(',', 1)]
        return name, float(free) / 1024.0
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None, None


def slot_workers(states, persistent, environ, device):
    """Worker count from the slot memory budget, or None when no slot budget is set.

    A persistent queue budgets for one service and one worker per state. A separate runner uses a full process per state.
    """
    from ..backends.device_profile import select

    name, _ = gpu_memory(environ)
    _, p, _ = select(name, device)
    slot = p.get('slot_pss_gb')
    if not slot:
        return None
    if persistent:
        n = int((slot - p['service_pss_gb']) // p['worker_pss_gb'])
    else:
        n = int(slot // p['state_process_pss_gb'])
    return max(1, min(states, n))


def auto_workers(states, threads, backend='numpy', persistent=False, environ=None, *, settings=None):
    """States prepared at once when --workers is not given: as many as the cores read right now allow with
    [CORES_LEFT_FREE] kept back, never more than the states or than [RAM_SHARE] of usable Linux RAM holds (minimum
    one worker). State preparation is single-threaded. Non-Linux hosts and hosts under 48 GB usable RAM
    normally keep at most 2 workers unless a GPU slot profile supplies the worker count."""
    ram = usable_ram_gb() if sys.platform == 'linux' else None
    by_ram = max(1, int(ram * RAM_SHARE // WORKER_RSS_GB)) if ram is not None else math.inf
    if backend == 'cupy':
        if environ is None:
            # External schedulers can size a queue without running pipeline.
            environ = dict(os.environ)
        if settings is None:
            from ..solve.solver_settings import SolverSettings

            settings = SolverSettings.from_environment(environ)
        slot = slot_workers(states, persistent, environ, settings.device)
        if slot is not None:
            return max(1, min(slot, by_ram, cpu_budget() // threads))
    if small_host():  # non-Linux hosts and Linux hosts under 48 GB keep 2
        return max(1, min(states, 2, by_ram, cpu_budget() // threads))
    by_cores = max(1, (cpu_budget() - CORES_LEFT_FREE) // threads)
    return max(1, min(states, by_cores, by_ram))


def auto_gpu_active(workers, backend, environ=None, *, settings=None):
    """Persistent-service states resident on the GPU at once when --gpu-active is not given: as many as [VRAM_SHARE]
    of the free GPU memory holds at the device profile's per-state cost, capped by workers. The cost includes
    [KSPLIT_STATE_VRAM_GB] unless ksplit is 0. The NumPy path defaults to 2."""
    if backend != 'cupy':
        return max(1, min(workers, 2))
    from ..backends.device_profile import select

    if environ is None:
        # External schedulers can size the service without running pipeline.
        environ = dict(os.environ)
    if settings is None:
        from ..solve.solver_settings import SolverSettings

        settings = SolverSettings.from_environment(environ)
    name, free = gpu_memory(environ)
    _, profile, _ = select(name, settings.device)
    per = profile.get('state_vram_gb') or 3.7
    if settings.transport.ksplit != 0:
        per += KSPLIT_STATE_VRAM_GB * 1e9 / 2**30  # the floor is decimal GB, as in vram_budget; free memory is GiB
    if free is None:
        return 1
    return max(1, min(workers, int(free * VRAM_SHARE // per)))


def prep_workers(workers, threads, host_cores, given, column_budget=None):
    """Per-state sizes of the preparation pools that the execution values `given` leave unset: max(1, host_cores //
    workers), and the column builds max(--threads, column_budget // workers) (its help; column_budget = cpu_budget(),
    which keeps macOS at 4: the RSS guard counts the state process only, not these pool children).
    Pool sizes preserve prepared values within rtol 1e-6 (parallel module tests).
    Returns (per_state, given pool names, {name: size} for the others)."""
    per_state = max(1, host_cores // max(1, workers))
    column = max(threads, (host_cores if column_budget is None else column_budget) // max(1, workers))
    explicit = [name for name in POOLS if name in given]
    sizes = {name: column if name == 'column_workers' else per_state for name in POOLS if name not in explicit}
    return per_state, explicit, sizes
