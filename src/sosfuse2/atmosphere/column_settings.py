"""Integration methods for main, solar and stratospheric columns."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

from ..foundation.run_file import fields


@dataclass(frozen=True, slots=True, kw_only=True)
class ColumnSettings:
    main_method: Literal['gl24', 'table-v1', 'exact'] = 'table-v1'
    sun_method: Literal['gl', 'exact'] = 'gl'
    # Native code, a plain loop over nodes, or the engine's segment sums.
    strato_walk: Literal['native', 'nodes', 'segments'] = 'native'
    strato_component_radius: bool = True

    @classmethod
    def resolve(cls, execution: Mapping[str, Any], environ: Mapping[str, str]) -> Self:
        mode = environ.get('SOSFUSE2_STRATO_HOST_NOPREFIX')
        return cls(
            **fields(execution, 'columns'),
            strato_walk='native' if mode is None else 'nodes' if mode == '1' else 'segments',
            strato_component_radius=environ.get('SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS', '1') != '0',
        )
