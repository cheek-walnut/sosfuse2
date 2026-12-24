"""Worker counts and cache locations for preparation."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from ..foundation.run_file import fields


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
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        columns = environ.get('SOSFUSE2_COLUMN_CACHE') or None
        job = environ.get('SOSFUSE2_COLUMN_CACHE_JOB', '').strip()
        attach = environ.get('STRATO_ATTACH_CACHE', '').strip()
        return cls(
            **fields(execution, 'preparation'),
            column_cache=columns,
            table_cache=environ.get('SOSFUSE2_COLUMN_TABLE_CACHE') or columns,
            job_root=Path(job) if job else None,
            attach_cache=Path(attach) if attach else None,
        )
