"""Settings for one solve."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

from ..atmosphere.column_settings import ColumnSettings
from ..backends.transport_settings import Device, Diagnostics, Mlx, Transport
from ..precompute.preparation_settings import Preparation


def parse_history(environ: Mapping[str, str]) -> Literal['device', 'host']:
    value = environ.get('SOSFUSE2_ANDERSON_HISTORY', 'device')
    if value not in ('host', 'device'):
        raise ValueError('E_ANDERSON_HISTORY: expected device or host')
    return value


def requested_block_size(environ: Mapping[str, str]) -> int | None:
    text = environ.get('SOSFUSE2_BLOCK_SIZE', '').strip()
    if text not in ('', '128', '256'):
        raise ValueError('E_KERNEL_BLOCK_SIZE: SOSFUSE2_BLOCK_SIZE must be 128 or 256')
    return int(text) if text else None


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

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        return cls(
            columns=ColumnSettings.from_environment(environ),
            preparation=Preparation.from_environment(environ),
            transport=Transport.from_environment(environ),
            device=Device.from_environment(environ),
            mlx=Mlx.from_environment(environ),
            diagnostics=Diagnostics.from_environment(environ),
            anderson_history=parse_history(environ),
            block_size=requested_block_size(environ),
        )
