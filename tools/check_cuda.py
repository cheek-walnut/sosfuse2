"""Compile representative transport programs to cubins with NVRTC. No CUDA device required."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import re

from sosfuse2.backends.cuda_source import source_locations
from sosfuse2.backends.flags import KSPLIT_VARIANTS
from sosfuse2.foundation import dependencies, paths
from sosfuse2.solve import ksplit_plan, layered_rayleigh, refracted_transport
from sosfuse2.solve.transport_program import CompileTarget, TransportProgram


@dataclass(frozen=True)
class Case:
    width: int = 15
    order: int = 16
    flags: tuple = ('STRATO',)
    first: bool = False
    phase: int = 0
    boundary: bool = False
    ray_limit: bool = False
    variant: str | None = None
    role: str | None = None
    fast_math: bool = False
    ground_sh: int = 0
    hg_table: bool = False

    def program(self):
        target = CompileTarget(self.order, self.flags)
        if self.role == 'lut':
            return target.strato_lut_program(self.width)
        if self.role == 'refracted':
            return refracted_transport.ray_source(self.order), refracted_transport.compile_options(
                target, self.width, self.first
            )
        spec = TransportProgram.select(
            target,
            self.width,
            self.first,
            self.phase,
            self.boundary,
            ray_limit=self.ray_limit,
            variant=self.variant,
            ground_sh_l=self.ground_sh,
            hg_table=self.hg_table,
            stage1=('FMAD', 'FASTMATH') if self.fast_math else (),
        )
        layout = spec.layout
        if self.role:
            layout = layout.producer(angular=self.role == 'angular', phase=self.phase)
        return spec.inputs(layout=layout)


@dataclass(frozen=True)
class Standalone:
    path: str
    options: tuple

    def program(self):
        return (paths.PKG / self.path).read_text(encoding='utf-8'), self.options


CASES = {
    'visitors': Standalone(dependencies.VISITOR_CUDA_SOURCE, ksplit_plan.visitor_options(False)),
    'metrics': Standalone(dependencies.METRICS_CUDA_SOURCE, ()),
    'layered': Standalone(dependencies.LAYERED_CUDA_SOURCE, layered_rayleigh.LAYERED_OPTIONS),
    'lut': Case(order=32, role='lut'),
    'first': Case(first=True, ray_limit=True, fast_math=True, hg_table=True),
    'first-direct': Case(first=True, ray_limit=True, fast_math=True),
    'mie': Case(first=True, flags=('STRATO', 'AEROSOL_2L', 'TROPO_MIE'), ray_limit=True),
    'ground': Case(order=32, first=True, phase=2, ground_sh=16),
    'clocks': Case(order=32, first=True, flags=('STRATO', 'EXP_SECTION_CLOCKS')),
    'warm': Case(width=1, flags=()),
    'polarized-first': Case(flags=('AEROSOL_POL', 'STRATO', 'TROPO_MIE'), first=True, ray_limit=True),
    'polarized-warm': Case(order=24, flags=('AEROSOL_POL', 'STRATO', 'TROPO_MIE'), boundary=True),
    'polarized-query': Case(flags=('AEROSOL_POL', 'TROPO_MIE'), phase=2),
    'warm-rays': Case(order=24, flags=('STRATO', 'WARM_RAYSPLIT'), ray_limit=True),
    'direct': Case(role='direct', boundary=True),
    'angular': Case(role='angular', fast_math=True),
    'angular-narrow': Case(role='angular', order=24, width=1, flags=()),
    'angular-wide': Case(role='angular', order=32),
    'query': Case(role='angular', phase=2, boundary=True),
    'sparse': Case(role='direct', phase=2, flags=()),
    'layers-first': Case(width=1, flags=('LAYERED_AIR',), first=True, ray_limit=True),
    'layers-warm': Case(width=1, flags=('LAYERED_AIR',), role='direct', fast_math=True),
    'refracted-first': Case(role='refracted', first=True),
    'refracted-warm': Case(role='refracted'),
    **{name: Case(variant=name, boundary=True, ray_limit=name == 'slimray') for name in KSPLIT_VARIANTS},
}


def checked(result):
    status, *values = result
    if status:
        raise RuntimeError(f'NVRTC: {status}')
    return values[0] if values else None


def compiler_options(options, arch, resources):
    """Include the CUDA 12 NVRTC defaults added by CuPy outside the kernel builders."""
    flags = [*options, f'--gpu-architecture={arch}', '--device-as-default-execution-space']
    if '--ftz=true' not in flags:
        flags.append('--ftz=true')
    if resources:
        flags.append('--ptxas-options=-v')
    return [flag.encode() for flag in flags]


_DIAGNOSTIC = re.compile(r'(?<![\w./\\])kernel\.cu\(([0-9]{1,10})\)')


def remap_log(case, log, source=None):
    """Keep NVRTC's diagnostic text but point into the files a contributor can edit."""
    lines = dict.fromkeys(int(match[1]) for match in _DIAGNOSTIC.finditer(log))
    if not lines:
        return log
    if source is None:
        source, _ = case.program()
    if isinstance(case, Standalone):
        count = len(source.splitlines())
        mapped = {line: (case.path, line) for line in lines if 1 <= line <= count}
    else:
        try:
            mapped = source_locations(source, lines)
        except (OSError, UnicodeError) as exc:
            return f'{log}\nCUDA source locations unavailable ({type(exc).__name__})'

    def replace(match):
        location = mapped.get(int(match[1]))
        if location is None:
            return match[0]
        path, line = location
        return f'{path}({line})'

    return _DIAGNOSTIC.sub(replace, log)


def compile_case(task):
    """Keep collecting logs from the remaining cases when one NVRTC call fails."""
    try:
        from cuda.bindings import nvrtc

        return compile_program(nvrtc, *task)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return False, f'{task[0]} failed ({type(exc).__name__}): {exc}'


def compile_program(nvrtc, name, arch, verbose, resources):
    case = CASES[name]
    source, flags = case.program()
    options = compiler_options(flags, arch, resources)
    program = checked(nvrtc.nvrtcCreateProgram(source.encode(), b'kernel.cu', 0, [], []))
    try:
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        log = ''
        if status or verbose or resources:
            buffer = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, buffer))
            log = remap_log(case, buffer.rstrip(b'\0').decode(errors='replace'), source)
        if status:
            return False, f'{name} failed ({status})\n{log}'
        size = checked(nvrtc.nvrtcGetCUBINSize(program))
        if not size:
            return False, f'{name} failed (empty cubin)\n{log}'
        return True, f'{name}  {size} cubin bytes' + ('\n' + log if log else '')
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*', help='case names, default all')
    parser.add_argument('--arch', default='sm_89', help='real target architecture, e.g. sm_80')
    parser.add_argument('--jobs', type=int, default=1, help='maximum concurrent compilations')
    parser.add_argument('--list', action='store_true', help='show case names and exit')
    parser.add_argument('--verbose', action='store_true', help='include successful compiler logs')
    parser.add_argument('--resources', action='store_true', help='include assembler register, memory and spill reports')
    args = parser.parse_args()
    if args.list:
        print(*CASES, sep='\n')
        return 0
    if unknown := set(args.cases) - CASES.keys():
        parser.error(f'unknown cases: {sorted(unknown)}')
    if args.jobs < 1 or not re.fullmatch(r'sm_[0-9]+[a-z]?', args.arch):
        parser.error('use --jobs >= 1 and a real architecture such as --arch sm_89')
    try:
        from cuda.bindings import nvrtc

        status, major, minor = nvrtc.nvrtcVersion()
        checked((status,))
    except (ImportError, RuntimeError, OSError) as exc:
        parser.error(f'NVRTC unavailable ({exc}). See docs/KERNEL.md for the optional dependencies')
    print(f'NVRTC {major}.{minor}  {args.arch}', flush=True)
    tasks = [(name, args.arch, args.verbose, args.resources) for name in args.cases or CASES]
    with ProcessPoolExecutor(max_workers=min(len(tasks), args.jobs)) as pool:
        failed = 0
        for ok, message in pool.map(compile_case, tasks):
            print(message, flush=True)
            failed += not ok
    print(f'{len(tasks) - failed}/{len(tasks)} programs compiled')
    return int(failed != 0)


if __name__ == '__main__':
    raise SystemExit(main())
