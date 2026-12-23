"""One transport specialization, shared by the launcher, companion kernels and offline compiler."""

from dataclasses import dataclass, field, replace

from ..backends.cuda_source import kernel_source, note_compile_error
from ..backends.flags import MOMENTS, KSPLIT_VARIANTS, resolve_config
from ..backends.sh_layout import FastTransport
from ..foundation.timers import stage
from ..foundation.top import Domain
from .ground_sh import GRID_INTERVALS


@dataclass(frozen=True, slots=True)
class CompileTarget:
    """Physical and numerical CUDA settings, independent of driver and process defaults.

    A live solver supplies its own source cache and snapshots the flags after
    atmospheric setup. Offline tools can specify the same inputs directly.
    """

    L: int
    flags: tuple[str, ...]
    domain: Domain = Domain()
    deterministic: bool = False
    sources: dict[tuple, str] = field(default_factory=dict, repr=False, compare=False)

    def config(self, W):
        return resolve_config(self.flags, W=W)

    def kernel_key(
        self,
        flags,
        W,
        width,
        first,
        phase,
        boundary,
        *,
        ground_sh_l=0,
        ray_limit=False,
        stage1=(),
        layout=None,
    ):
        """Separate orders, profile grids and layouts in the resident service's program cache."""
        key = (tuple(flags), W, width, int(first), int(phase), int(boundary), ('L', self.L))
        key += (
            ('PROFILE_N', self.domain.n),
            ('TOP_KM', self.domain.top_km),
            ('PROFILE_STEP', self.domain.step_km),
            ('AIR_END_KM', self.domain.air_end),
            ('LOWER_END_KM', self.domain.lower_end),
        )
        if layout is None:
            layout = FastTransport.select(
                self.L, self.config(W), first, phase, boundary, ray_limit, 'SINV' in flags, ground_sh_l=ground_sh_l
            )
        if defines := layout.defines():
            key += (defines,)
        if self.deterministic:
            key += ('DETERMINISTIC',)
        if ground_sh_l:
            key += (('GROUND_SH_L', ground_sh_l),)
        if ray_limit:
            key += ('LAUNCH_RAY_LIMIT',)
        return (key, stage1) if stage1 else key

    def attribute_suffix(self):
        domain = self.domain
        return (
            f'_L{self.L}_det{int(self.deterministic)}_profileN{domain.n}'
            f'_top{float(domain.top_km).hex()}_step{float(domain.step_km).hex()}'
            f'_air{float(domain.air_end).hex()}_lower{float(domain.lower_end).hex()}'
        )

    def transport_options(self, layout, flags, stage1, first, phase, boundary):
        return (
            '-std=c++17',
            '--fmad=true' if 'FMAD' in stage1 else '--fmad=false',
            '--prec-div=false' if 'FASTMATH' in stage1 else '--prec-div=true',
            '--prec-sqrt=false' if 'FASTMATH' in stage1 else '--prec-sqrt=true',
            f'-DFW={layout.W}',
            f'-DSOSFUSE2_DETERMINISTIC={int(self.deterministic)}',
            *(f'-DSOSFUSE2_{f}' for f in stage1 if f != 'FMAD'),
            *(f'-D{f}' for f in flags),
            f'-DK_FIRST={int(first)}',
            f'-DK_PHASE={int(phase)}',
            f'-DK_BOUNDARY={int(boundary)}',
            *self.domain.defines(),
            *layout.defines(),
        )

    @staticmethod
    def _entries(layout, phase):
        if layout.role == 'first':
            if phase == 2:
                return ('backends/kernel/first_light.cu', 'backends/kernel/fast_producers.cu')
            return ('backends/kernel/first_light.cu', 'backends/kernel/projection.cu')
        if layout.role in ('direct', 'angular'):
            return (
                'backends/kernel/fast_warm.cu',
                'backends/kernel/fast_producers.cu',
                'backends/kernel/projection.cu',
                'backends/kernel/ksplit_producer.cu',
            )
        return (
            'backends/kernel/fused_transport.cu',
            'backends/kernel/projection.cu',
            'backends/kernel/ksplit_producer.cu',
        )

    def transport_program(self, layout, flags, stage1, first, phase, boundary, *, ray_limit=False, ground_sh_l=0):
        """Return the exact CUDA translation unit and compiler options without loading a GPU module."""
        # Compile only the kernel family needed by this role. Reuse one source string per
        # (L, combine, entries), with the same lifetime as this solver's compiled programs.
        combine = self.config(layout.W).c3_fw15 and not first
        entries = self._entries(layout, phase)
        source_key = (self.L, combine, entries)
        if source_key not in self.sources:
            self.sources[source_key] = kernel_source(self.L, combine=combine, entries=entries)
        options = self.transport_options(layout, flags, stage1, first, phase, boundary)
        if ray_limit:
            options += ('-DLAUNCH_RAY_LIMIT',)
        if ground_sh_l:
            options += (f'-DGROUND_SH_L={ground_sh_l}', f'-DGROUND_SH_GRID={GRID_INTERVALS}')
        return self.sources[source_key], options

    def strato_lut_program(self, W):
        """Translation unit and compiler flags shared by LUT builds and offline checks."""
        options = ('-std=c++17', '--fmad=false', '--prec-div=true', '--prec-sqrt=true', f'-DFW={W}')
        options += (f'-DSOSFUSE2_DETERMINISTIC={int(self.deterministic)}',)
        options += tuple('-D' + f for f in resolve_config(self.flags, role='lut', W=W).flags)
        return kernel_source(entries=('backends/kernel/strato_lut.cu',)), options + self.domain.defines()


@dataclass(frozen=True, slots=True)
class TransportProgram:
    """A snapshot of the switches used to compile one pass. It owns no device or solver state."""

    target: CompileTarget
    layout: FastTransport
    width: int
    flags: tuple[str, ...]
    stage1: tuple[str, ...]
    first: bool
    phase: int
    boundary: bool
    ray_limit: bool
    ground_sh_l: int

    @classmethod
    def select(
        cls,
        target: CompileTarget,
        W,
        first=False,
        phase=MOMENTS,
        boundary=False,
        *,
        variant=None,
        ray_limit=False,
        ground_sh_l=0,
        stage1=(),
        width=None,
        hg_table=False,
    ):
        if W not in (1, 15):
            raise ValueError('E_WAVELENGTHS: kernel specializes to 1 or 15 wavelengths')
        cfg = target.config(W)
        flags = cfg.defines
        if variant:
            flags = tuple(sorted(set(flags) | set(KSPLIT_VARIANTS[variant])))
        layout = FastTransport.select(
            target.L, cfg, first, phase, boundary, ray_limit, bool(variant), ground_sh_l=ground_sh_l
        )
        if hg_table:
            if not layout.hg:
                raise ValueError('E_HG_TABLE: only fast first light with Henyey-Greenstein aerosols reads the table')
            layout = replace(layout, hg_table=True)
        return cls(
            target, layout, W if width is None else width, flags, stage1, first, phase, boundary, ray_limit, ground_sh_l
        )

    def key(self):
        """Entry points from the same translation unit share this prefix in the RawKernel cache."""
        return self.target.kernel_key(
            self.flags,
            self.layout.W,
            self.width,
            self.first,
            self.phase,
            self.boundary,
            ground_sh_l=self.ground_sh_l,
            ray_limit=self.ray_limit,
            stage1=self.stage1,
            layout=self.layout,
        )

    def inputs(self, *, layout=None):
        """Fast producers can specialize the same pass with a different staging layout."""
        return self.target.transport_program(
            self.layout if layout is None else layout,
            self.flags,
            self.stage1,
            self.first,
            self.phase,
            self.boundary,
            ray_limit=self.ray_limit,
            ground_sh_l=self.ground_sh_l,
        )

    def attribute_name(self):
        W = self.layout.W
        name = '+'.join(self.flags) or 'default'
        label = f'{name}:{W}_first{int(self.first)}_phase{self.phase}_boundary{int(self.boundary)}_tile{self.width}'
        if self.ray_limit:
            label += '_raylimit'
        if self.layout.hg_table:
            label += '_hgtable'
        if self.ground_sh_l:
            label += f'_groundsh{self.ground_sh_l}'
        # A cache hit after changing stage-1 flags must restore the matching diagnostics.
        options = ''.join('_' + flag for flag in self.stage1)
        return label + options + self.target.attribute_suffix()

    def attributes(self, raw, options):
        return dict(
            raw.attributes,
            compiler='NVRTC',
            implicit_fma='--fmad=true' in options,
            stage1=list(self.stage1),
            coordinate_precision='FP32',
            flags=list(self.flags),
            profile_n=self.target.domain.n,
        )


def compile_entry(xp, name, inputs):
    """Compile eagerly so the caller can inspect the entry's resource usage before launch."""
    code, options = inputs
    with stage('raw_compile'):
        try:
            raw = xp.RawKernel(code, name, options=options, backend='nvrtc')
            raw.compile()
        except Exception as exc:
            note_compile_error(exc)
            raise
    return raw
