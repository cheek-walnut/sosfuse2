"""Values shared by a launch and the progressively more specific stages of one attempt."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..backends.sh_layout import FastTransport


@dataclass(frozen=True, slots=True, eq=False)
class FastPlan:
    """One producer choice for an entire pass. Recompute the cell ranges after compilation.

    The source and optional table remain resident across chunks. The compiled
    kernels' local memory is charged separately when the final ranges are chosen.
    """

    layout: FastTransport
    chunks: list[tuple[int, int]]
    work: np.ndarray
    resident_bytes: int
    owners: np.ndarray | None = None
    zero_volume: bool = False
    kernels: dict | None = None

    @property
    def angular(self):
        return self.layout.role == 'angular'


@dataclass(slots=True)
class LaunchMetrics:
    """Reset the report per attempt but retain table time across retries."""

    report: dict = field(default_factory=dict)
    table_seconds: float = 0.0
    table_max_seconds: float = 0.0

    def charge(self, seconds):
        """Count each device launch, including multiple kernels in one cell chunk."""
        self.report['gpu_seconds'] += seconds
        self.report['max_seconds'] = max(self.report['max_seconds'], seconds)

    def finish_chunk(self, cells=0, *, rays=None):
        self.report['chunks'] += 1
        self.report['max_cells'] = max(self.report['max_cells'], cells)
        if rays is not None:
            self.report['max_rays'] = max(self.report['max_rays'], rays)

    def charge_table(self, seconds):
        self.table_seconds += seconds
        self.table_max_seconds = max(self.table_max_seconds, seconds)


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchRequest:
    first: bool
    phase: int
    has_boundary: bool
    record: str | None
    table_query: bool
    section_dir: Path | None


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchConstants(LaunchRequest):
    xp: object
    c: dict
    dc: dict
    W: int
    ncell: int
    nr: int
    ks: bool
    kb: dict | None


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchOutputs(LaunchConstants):
    src: object
    moments: object
    flux: object
    query: object
    bd: object
    executor: object
    split: object


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchInputs(LaunchOutputs):
    args: dict
    ground_sh_l: int
    metrics: LaunchMetrics


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchOrder(LaunchInputs):
    mode: str
    step: int | None
    flux_only: bool


@dataclass(frozen=True, kw_only=True, eq=False)
class LaunchPlan(LaunchOrder):
    fast: FastPlan | None
    order_cells: bool
    nsplit: int
    split_scratch: object
    split_flux: object
    split_count: object
    section_buffer: object


@dataclass(frozen=True, kw_only=True, eq=False)
class WorkRanges(LaunchPlan):
    layer_work: object
    ray_sync: object
    ray_mode: bool
    ray_spans: object
    cell_offsets: object
    ray_rads: object
    requires_split: bool


@dataclass(frozen=True, kw_only=True, eq=False)
class SelectedKernels(WorkRanges):
    variant: str | None
    kind: str
    raws: list | None
    raw: object
    fast_first: bool
    warm_work: object
    warm_rate: float | None
    hg_pages: object


@dataclass(frozen=True, kw_only=True, eq=False)
class Dispatch(SelectedKernels):
    grid_y: int
    block: tuple
    shared: int
    cum: object
