"""Transport choices, device limits, MLX and diagnostics."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from . import device_profile, flags, vram_budget


def ground_order(value: str) -> int:
    text = value.strip()
    if text not in ('0', '16', '24', '32'):
        raise ValueError('E_GROUND_SH_L: expected 0,16,24,32')
    return int(text)


def split_fallback(value: str) -> bool:
    if value not in ('0', '1'):
        raise ValueError('E_KSPLIT_FALLBACK: expected 0 or 1')
    return value == '1'


def verify_tolerance(key: str, text: str) -> float:
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise ValueError(f'E_KSPLIT_VERIFY: {key} must be finite and nonnegative') from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'E_KSPLIT_VERIFY: {key} must be finite and nonnegative')
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class Transport:
    flags: tuple[str, ...] = ()
    ground_sh: int = 0
    deterministic: bool = False
    fmad: bool | None = None
    fastmath: bool | None = None
    ksplit: int | None = None
    ksplit_fallback: bool = True
    ksplit_aero_mb: float | None = None
    fl_project: bool = False
    verify: bool = False
    verify_rtol: float = 1e-5
    verify_atol: float = 1e-7

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        names = flags.parse_kernel_flags(environ.get('SOSFUSE2_KERNEL_FLAGS', ''))
        mode = flags.parse_ksplit(environ.get('SOSFUSE2_KSPLIT', ''))
        aero = environ.get('SOSFUSE2_KSPLIT_AERO_MB', '').strip()
        if aero:
            # Reject values that do not convert to a byte count.
            vram_budget.aerosol_limit_bytes(aero)
        rtol = 'SOSFUSE2_KSPLIT_VERIFY_RTOL'
        atol = 'SOSFUSE2_KSPLIT_VERIFY_ATOL'
        return cls(
            flags=names,
            ground_sh=ground_order(environ.get('SOSFUSE2_GROUND_SH_L', '0')),
            deterministic=flags.parse_deterministic(environ.get('SOSFUSE2_DETERMINISTIC', '0')),
            fmad=flags.stage1_override('FMAD', environ.get('SOSFUSE2_FMAD', '')),
            fastmath=flags.stage1_override('FASTMATH', environ.get('SOSFUSE2_FASTMATH', '')),
            ksplit=int(mode) if mode else None,
            ksplit_fallback=split_fallback(environ.get('SOSFUSE2_KSPLIT_FALLBACK', '1')),
            ksplit_aero_mb=float(aero) if aero else None,
            fl_project=environ.get('SOSFUSE2_FL_PROJECT', '').strip() == '1',
            verify=environ.get('SOSFUSE2_KSPLIT_VERIFY', '').strip() == '1',
            verify_rtol=verify_tolerance(rtol, environ.get(rtol, '1e-5')),
            verify_atol=verify_tolerance(atol, environ.get(atol, '1e-7')),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Device:
    profile: str | None = None
    # None keeps the value of the device profile. 0 turns a time limit off.
    budget_seconds: float | None = None
    target_seconds: float | None = None
    pause_ms: float | None = None
    cells: int | None = None
    pool_limit_gib: float | None = None
    field_reserve: float = 30
    field_reserve_min: float | None = None
    compile_cache: Path | None = None
    vram_trace: bool = False

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        budget = 'SOSFUSE2_LAUNCH_BUDGET_SECONDS'
        target = 'SOSFUSE2_LAUNCH_TARGET_SECONDS'
        reserve = 'SOSFUSE2_FIELD_RESERVE'
        minimum = 'SOSFUSE2_FIELD_RESERVE_MIN'
        cache = environ.get('SOSFUSE2_COMPILE_CACHE', '').strip()
        return cls(
            profile=device_profile.parse_profile(environ.get('SOSFUSE2_DEVICE_PROFILE', '')),
            budget_seconds=device_profile.launch_seconds(budget, environ.get(budget)),
            target_seconds=device_profile.launch_seconds(target, environ.get(target)),
            pause_ms=device_profile.launch_pause(environ.get('SOSFUSE2_LAUNCH_PAUSE_MS')),
            cells=device_profile.parse_cells(environ.get('SOSFUSE2_LAUNCH_CELLS', '')),
            pool_limit_gib=device_profile.pool_limit_gib(environ.get('SOSFUSE2_POOL_LIMIT_GIB', '')),
            field_reserve=device_profile.parse_reserve(reserve, environ.get(reserve, '')) or 30,
            field_reserve_min=device_profile.parse_reserve(minimum, environ.get(minimum, '')),
            compile_cache=Path(cache) if cache else None,
            vram_trace=environ.get('SOSFUSE2_VRAM_TRACE') == '1',
        )


def mlx_enabled(text: str) -> bool:
    value = text.strip()
    if value not in ('', '0', '1'):
        raise ValueError('E_MLX: SOSFUSE2_MLX must be 0 or 1')
    return value == '1'


def mlx_tile_samples(text: str) -> int:
    value = text.strip()
    if not value:
        return 1 << 20
    try:
        n = int(value)
        if n > 0:
            return n
    except ValueError:
        pass
    raise ValueError(f'E_MLX_TILE_SAMPLES: SOSFUSE2_MLX_TILE_SAMPLES must be a positive integer, got {value!r}')


@dataclass(frozen=True, slots=True, kw_only=True)
class Mlx:
    enabled: bool = False
    tile_samples: int = 1 << 20
    eval_shadow: bool = False
    query_shadow: bool = False

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        return cls(
            enabled=mlx_enabled(environ.get('SOSFUSE2_MLX', '')),
            tile_samples=mlx_tile_samples(environ.get('SOSFUSE2_MLX_TILE_SAMPLES', '')),
            eval_shadow=environ.get('SOSFUSE2_MLX_EVAL_SHADOW', '').strip() == '1',
            query_shadow=environ.get('SOSFUSE2_MLX_QUERY_SHADOW', '').strip() == '1',
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Diagnostics:
    section_clocks: Path | None = None
    nvtx: bool = False
    vprod_dump: str | None = None
    wf_dump: str | None = None
    export_moment: bool = False

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        section = environ.get('SOSFUSE2_SECTION_CLOCKS_DIR', '').strip()
        return cls(
            section_clocks=Path(section) if section else None,
            nvtx=environ.get('SOSFUSE2_P2MIN_NVTX', '0') == '1',
            vprod_dump=environ.get('SOSFUSE2_VPROD_DUMP', '').strip() or None,
            wf_dump=environ.get('SOSFUSE2_WF_DUMP') or None,
            export_moment=environ.get('SOSFUSE2_EXPORT_MOMENT') == '1',
        )
