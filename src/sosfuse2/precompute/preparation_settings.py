"""Worker counts and cache locations for preparation."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self


def positive_workers(name: str, value: str | int) -> int:
    try:
        count = int(value)
        if count > 0:
            return count
    except ValueError:
        pass
    if name in ('COLUMN', 'GEOMETRY'):
        raise ValueError(f'E_{name}_WORKERS: SOSFUSE2_{name}_WORKERS must be a positive integer')
    raise ValueError(f'E_{name}_WORKERS: expected positive integer')


def _workers(name: str, text: str) -> int | None:
    text = text.strip()
    return positive_workers(name, text) if text else None


@dataclass(frozen=True, slots=True, kw_only=True)
class Preparation:
    # None lets each pool use all available CPUs.
    column_workers: int | None = None
    sun_workers: int | None = None
    ground_workers: int | None = None
    geometry_workers: int | None = None
    host_cache: bool = True
    column_cache: str | None = None
    table_cache: str | None = None
    job_root: Path | None = None
    attach_cache: Path | None = None

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        columns = environ.get('SOSFUSE2_COLUMN_CACHE') or None
        job = environ.get('SOSFUSE2_COLUMN_CACHE_JOB', '').strip()
        attach = environ.get('STRATO_ATTACH_CACHE', '').strip()
        return cls(
            column_workers=_workers('COLUMN', environ.get('SOSFUSE2_COLUMN_WORKERS', '')),
            sun_workers=_workers('SUN', environ.get('SOSFUSE2_SUN_WORKERS', '')),
            ground_workers=_workers('GROUND', environ.get('SOSFUSE2_GROUND_WORKERS', '')),
            geometry_workers=_workers('GEOMETRY', environ.get('SOSFUSE2_GEOMETRY_WORKERS', '')),
            host_cache=environ.get('SOSFUSE2_HOST_CACHE', '1') != '0',
            column_cache=columns,
            table_cache=environ.get('SOSFUSE2_COLUMN_TABLE_CACHE') or columns,
            job_root=Path(job) if job else None,
            attach_cache=Path(attach) if attach else None,
        )
