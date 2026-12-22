"""Read or build the checked aerosol column file of one scale height."""

from dataclasses import dataclass
import hashlib
import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def packed_ray_count(geometry):
    """Return the recorded ray count or None if the layout cannot supply it."""
    try:
        rays = json.loads((geometry.cache / 'packed/layout.json').read_text())['rays']
        return rays if type(rays) is int and rays >= 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_column(path, rays):
    """Read one checked snapshot of a raw aerosol column, or return None on a cache miss."""
    import numpy as np

    side = path.with_suffix('.f4.sha256')
    try:
        if path.is_symlink() or side.is_symlink() or not path.is_file() or not side.is_file():
            return None
        digest = side.read_bytes().strip()
        if path.stat().st_size != 4 * rays:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) != 4 * rays or hashlib.sha256(data).hexdigest().encode('ascii') != digest:
        return None
    column = np.frombuffer(data, 'f4')
    return column if np.isfinite(column).all() else None


@dataclass(frozen=True, slots=True, eq=False)
class Column:
    values: 'np.ndarray'
    method: str
    source_height: float | None
    ready: bool  # True only for a verified snapshot found before acquiring the writer lock.


def write_column(path, column, rays):
    """Validate and publish one column while the caller holds its writer lock."""
    import numpy as np

    column = np.asarray(column, dtype='f4')
    if column.shape != (rays,):
        raise RuntimeError('E_AEROSOL_COLUMN: wrong length')
    if not np.isfinite(column).all():
        raise RuntimeError('E_AEROSOL_COLUMN: nonfinite values')
    data = column.tobytes()
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    side = path.with_suffix('.f4.sha256')
    side_tmp = tmp.with_suffix('.sha256.tmp')
    try:
        tmp.write_bytes(data)
        side_tmp.write_text(hashlib.sha256(data).hexdigest() + '\n', encoding='ascii')
        os.replace(tmp, path)
        os.replace(side_tmp, side)
    finally:
        tmp.unlink(missing_ok=True)
        side_tmp.unlink(missing_ok=True)
    return column
