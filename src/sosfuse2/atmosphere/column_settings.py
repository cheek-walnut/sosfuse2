"""Integration methods for main, solar and stratospheric columns."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self


@dataclass(frozen=True, slots=True, kw_only=True)
class ColumnSettings:
    main_method: Literal['gl24', 'table-v1', 'exact'] = 'table-v1'
    sun_method: Literal['gl', 'exact'] = 'gl'
    # Native code, a plain loop over nodes, or the engine's segment sums.
    strato_walk: Literal['native', 'nodes', 'segments'] = 'native'
    strato_component_radius: bool = True

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Self:
        main = environ.get('SOSFUSE2_COLUMN_METHOD', 'table-v1').strip()
        if main not in ('gl24', 'table-v1', 'exact'):
            raise ValueError('E_COLUMN_METHOD: expected gl24, table-v1 or exact')
        sun = environ.get('SOSFUSE2_SUN_METHOD', '').strip() or 'gl'
        if sun not in ('gl', 'exact'):
            raise ValueError('E_SUN_METHOD: expected gl or exact')
        mode = environ.get('SOSFUSE2_STRATO_HOST_NOPREFIX')
        return cls(
            main_method=main,
            sun_method=sun,
            strato_walk='native' if mode is None else 'nodes' if mode == '1' else 'segments',
            strato_component_radius=environ.get('SOSFUSE2_STRATO_HOST_COMPONENT_RADIUS', '1') != '0',
        )
