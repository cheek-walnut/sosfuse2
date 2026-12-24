"""Settings for one solve."""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, Literal, Self

from ..atmosphere.column_settings import ColumnSettings
from ..backends.transport_settings import Device, Diagnostics, Mlx, Transport
from ..foundation import run_file
from ..precompute.preparation_settings import Preparation


@dataclass(frozen=True, slots=True, kw_only=True)
class SolverSettings:
    columns: ColumnSettings = ColumnSettings()
    preparation: Preparation = Preparation()
    transport: Transport = Transport()
    device: Device = Device()
    mlx: Mlx = Mlx()
    diagnostics: Diagnostics = Diagnostics()
    anderson_history: Literal['device', 'host'] = 'device'
    # CUDA threads per block. None: the size recorded with a stored source, else 128.
    block_size: int | None = None
    # Limit of the resident memory of one process in GB. None: the rule of foundation/host_limits.py.
    rss_gb: float | None = None

    @classmethod
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        """Settings from checked execution values (foundation/run_file.py) and the path and diagnostic variables."""
        return cls(
            columns=ColumnSettings.resolve(execution, environ),
            preparation=Preparation.resolve(execution, environ),
            transport=Transport.resolve(execution, environ),
            device=Device.resolve(execution, environ),
            mlx=Mlx.resolve(execution, environ),
            diagnostics=Diagnostics.resolve(environ),
            **run_file.fields(execution, ''),
        )

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        """Settings of a Python caller that passes none: the variables, without a run file or options."""
        environ = dict(environ)
        given = run_file.execution(environ)
        if given.retired:
            warnings.warn(run_file.retired_message(given.retired), FutureWarning, stacklevel=2)
        return cls.resolve(given.values, environ)

    def execution_value(self, name: str) -> Any:
        """The resolved value of one execution key; None where the device or the state decides."""
        return attrgetter(run_file.EXECUTION[name].field)(self)
