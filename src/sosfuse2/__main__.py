"""Front door: `python -m sosfuse2 <command> [arguments ...]`.

A command is the name of a runnable module, and the front door replaces its own process with
`python -B -m sosfuse2.<layer>.<command> [arguments ...]` on the same interpreter. The arguments, the standard streams
and the exit status are therefore those of the module. This file imports only the standard library, so an unknown
command stops with exit status 2 before any computing module is loaded. When the word given is close to one command
(hyphens for underscores, capitals, a module path, a small typo, the start of a name), the refusal names that command.
`--version` prints the package version; it reads foundation/version.py, which holds that string and nothing else.
Each module stays runnable directly with `python -B -m sosfuse2.<layer>.<command>`.
"""

import os
import sys

# The command table. Each row is (module under sosfuse2, one-line summary); the command is the last part of the module
# name. tests/test_entry_points.py keeps this table equal to the modules that have a `__main__` block.
GROUPS = (
    ('Solve and tables', (
        ('jobs.run_state', 'solve one state and write its table and meta.json'),
        ('outputs.radiance_table', 'table from a stored source field'),
        ('outputs.stokes', 'linear Stokes spectra for selected sightlines from a stored source'),
        ('outputs.xyz_table', 'CIE XYZ and scotopic luminance channels from a spectral table'),
        ('jobs.tables_from_sources', 'tables for the stored source fields of a work root'),
    )),
    ('Queues and preparation', (
        ('jobs.pipeline', 'queue of states with overlapping preparation'),
        ('jobs.plan_queue', 'CPU work and cache hits that a queue would have'),
        ('jobs.cache_store', 'shared copy of the geometry, attach and column caches'),
        ('jobs.precompile', 'fill the NVRTC kernel cache before a queue starts'),
        ('asset_tools.prepare_minor_absorbers', 'prepare the O4 table in the work root, once'),
    )),
    ('Checks and diagnostics', (
        ('checks.gate', 'compatibility name for reference_checks'),
        ('checks.reference_checks', 'numerical checks against fixed references'),
        ('checks.solver_diagnostics', 'solver self-test, benchmark and validation runs'),
        ('checks.kernel_diagnostics', 'kernel diagnostic records'),
        ('checks.stratosphere_checks', 'stratospheric layer measurements and checks'),
        ('foundation.available_cpus', 'cores this process may use'),
    )),
    ('Assets and kernel settings', (
        ('asset_tools.generate_density_profile', 'US 1976 density and ozone-shape profile asset'),
        ('asset_tools.generate_minor_absorbers', 'NO2 asset and O4 table from their source files'),
        ('asset_tools.generate_strato_optics', 'stratospheric sulfate Mie table'),
        ('asset_tools.generate_aerosol_polarization', 'polarization tables of the two aerosol Mie tables'),
        ('asset_tools.generate_tropo_optics', 'tropospheric aerosol Mie table'),
        ('asset_tools.generate_upper_air', 'effective air density of the upper atmosphere'),
        ('asset_tools.strato_states', 'nine sulfate diagnostic states'),
        ('backends.flags_env', 'shell exports for a kernel config (default C3)'),
    )),
    ('Reading the code', (
        ('jobs.walkthrough', 'follow one small state through the solver'),
    )),
    ('Internal (started by another command, not run by hand)', (
        ('jobs.pipeline_execution', 'GPU service of `pipeline --persistent`'),
    )),
)
COMMANDS = {module.rpartition('.')[2]: f'sosfuse2.{module}' for _, rows in GROUPS for module, _ in rows}

USAGE = 'usage: python -m sosfuse2 <command> [arguments ...]'
INTRO = (
    'Runs `python -B -m sosfuse2.<layer>.<command> [arguments ...]` and exits with its status. The arguments go to\n'
    'that module unchanged; its options are described in the module. The layer is the folder of the module file.\n'
    '`python -m sosfuse2 --version` prints the package version.'
)


def listing():
    width = max(map(len, COMMANDS)) + 2
    lines = [USAGE, '', INTRO]
    for title, rows in GROUPS:
        lines += ['', f'{title}:']
        lines += [f'  {m.rpartition(".")[2]:<{width}}{m.partition(".")[0]:<13}{summary}' for m, summary in rows]
    return '\n'.join(lines)


def closest(word):
    """The command that a word which is no command most likely stands for, or None. Commands of the internal group
    are never offered."""
    import difflib

    offered = [m.rpartition('.')[2] for title, rows in GROUPS if not title.startswith('Internal') for m, _ in rows]
    name = word.lstrip('-').rpartition('.')[2].replace('-', '_').lower()
    found = difflib.get_close_matches(name, offered, n=1, cutoff=0.75)
    if not found and name:
        found = [command for command in offered if command.startswith(name)]  # the start of exactly one command
    return found[0] if len(found) == 1 else None


def main(argv):
    if not argv or argv[0] in ('-h', '--help'):
        print(listing())
        return 0
    if argv[0] in ('-V', '--version'):
        from .foundation.version import __version__

        print(f'sosfuse2 {__version__}')
        return 0
    module = COMMANDS.get(argv[0])
    if module is None:
        refusal = f'E_UNKNOWN_COMMAND: {argv[0]!r}; `python -m sosfuse2 --help` lists the commands'
        near = closest(argv[0])
        if near is not None:
            refusal += f'. Did you mean `{near}`?'
        print(f'{USAGE}\n{refusal}', file=sys.stderr)
        return 2
    sys.stdout.flush()
    sys.stderr.flush()
    # exec, not a child process: the process keeps the module's own command line (tables_from_sources.live_workers
    # recognises a running solve by it) and its exit status.
    flags = ['-I', '-B'] if sys.flags.isolated else ['-B']
    os.execv(sys.executable, [sys.executable, *flags, '-m', module, *argv[1:]])


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
