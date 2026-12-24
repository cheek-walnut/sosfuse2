"""Transport choices, device limits, MLX and diagnostics."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from ..foundation.run_file import fields
from . import device_profile, flags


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
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        given = fields(execution, 'transport')
        if 'flags' in given:
            given['flags'] = flags.resolve_config(given['flags']).flags
        rtol = 'SOSFUSE2_KSPLIT_VERIFY_RTOL'
        atol = 'SOSFUSE2_KSPLIT_VERIFY_ATOL'
        return cls(
            **given,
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
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        given = fields(execution, 'device')
        if 'profile' in given:
            device_profile.check_profile(given['profile'])
        cache = environ.get('SOSFUSE2_COMPILE_CACHE', '').strip()
        return cls(
            **given,
            compile_cache=Path(cache) if cache else None,
            vram_trace=environ.get('SOSFUSE2_VRAM_TRACE') == '1',
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Mlx:
    enabled: bool = False
    tile_samples: int = 1 << 20
    eval_shadow: bool = False
    query_shadow: bool = False

    @classmethod
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        return cls(
            **fields(execution, 'mlx'),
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
    def resolve(cls, environ: Mapping[str, str]) -> Self:
        section = environ.get('SOSFUSE2_SECTION_CLOCKS_DIR', '').strip()
        return cls(
            section_clocks=Path(section) if section else None,
            nvtx=environ.get('SOSFUSE2_P2MIN_NVTX', '0') == '1',
            vprod_dump=environ.get('SOSFUSE2_VPROD_DUMP', '').strip() or None,
            wf_dump=environ.get('SOSFUSE2_WF_DUMP') or None,
            export_moment=environ.get('SOSFUSE2_EXPORT_MOMENT') == '1',
        )
