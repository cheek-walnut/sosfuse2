"""Offline cross-section loader. NO2 is packaged; O4 is explicitly prepared."""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from ..foundation import paths, content_identity as source_identity

# The O4 rules version and the SHA-256 of the HITRAN CIA source file. load() checks both on a prepared O4 asset;
# asset_tools/generate_minor_absorbers.py imports them from here and writes them into the asset it builds.
RULES_VERSION = 'b2-s2-v2'   # v2: missing-marker policy, interior gaps and unknown markers refused
CIA_SHA = '0146acfe5c1414b8deaa56be9a63159154479d5804d1615855888a2e1efd4961'

NO2 = paths.ASSETS / 'no2_vandaele1998_fine.json'
O4_NAME = 'o4_hitran2024_fine.json'
PREPARE = 'python -m sosfuse2.asset_tools.prepare_minor_absorbers (--cia FILE | --download)'
UNITS = {
    'no2_220K': 'm^2 molecule^-1 (0.1 nm cell mean)',
    'o4': 'm^5 molecule^-2 (0.1 nm cell mean; absorption coefficient = o4 * n_O2^2)',
}


def fine_grid():
    fine = json.loads((paths.ASSETS / 'spectra_fine.json').read_text())
    return fine, np.asarray(fine['wavelength_nm'], float)


def asset_fields(fine, generator_file):
    gen = generator_file.read_bytes()
    return dict(wavelength_reference=fine['wavelength_reference'], wavelength_nm=fine['wavelength_nm'],
                definition=('0.1 nm cell means [x-0.05, x+0.05] of the source linear interpolant on the spectra_fine.json grid, '
                            '7 significant digits; band means integrate this grid with the trapezoid rule (spectral.py), '
                            'point values interpolate it (a filtered spectrum, like the solar column).'),
                # Historical value: part of the O4 physics identity.
                generator=dict(module='sosfuse2.generate_minor_absorbers', rules_version=RULES_VERSION,
                               sha256=hashlib.sha256(gen).hexdigest(), identity_sha256=source_identity.file_sha(generator_file)))


def o4_path():
    """Where the prepared O4 asset lives. Locating it never creates the work root: a reader only needs to know
    whether the file is there, and prepare() creates the directory before writing."""
    return paths.work_root(create=False) / 'assets' / O4_NAME


@overload
def load(kind: str, *, required: Literal[True] = True, path: Path | None = None) -> dict[str, Any]: ...


@overload
def load(kind: str, *, required: bool, path: Path | None = None) -> dict[str, Any] | None: ...


def load(kind, *, required=True, path=None):
    """Validated FP64 values, content identity, byte-integrity SHA, and metadata. Never downloads."""
    path = path or (NO2 if kind == 'no2' else o4_path())
    try:
        present = path.is_file()
    except OSError:  # an unreadable parent: Python before 3.14 raises here instead of returning False
        present = False
    if not present and kind == 'o4':
        if not required:
            return None
        raise ValueError(f'E_O4_ASSET_MISSING: run {PREPARE}; expected {path}')
    raw = path.read_bytes()
    doc = json.loads(raw)
    field = 'no2_220K' if kind == 'no2' else 'o4'
    if kind == 'o4' and (
        doc.get('generator', {}).get('rules_version') != RULES_VERSION
        or doc.get('source', {}).get('sha256') != CIA_SHA
    ):
        raise ValueError('E_O4_ASSET_STALE: source SHA or rules version differs; run ' + PREPARE)
    grid = np.asarray(doc['wavelength_nm'], 'f8')
    values = np.asarray(doc[field], 'f8')
    name = NO2.name if kind == 'no2' else O4_NAME
    return dict(wavelength_nm=grid, values=values, sha256=source_identity.asset_identity(raw, name),
                raw_sha256=hashlib.sha256(raw).hexdigest(), meta=doc)


def canonical_hashes(value):
    if not isinstance(value, dict):
        return value
    names = dict(no2=NO2.name, o4=O4_NAME)
    result = dict(value)
    for kind, digest in value.items():
        if kind not in names or not isinstance(digest, str):
            continue
        result[kind] = source_identity.asset_digest(names[kind], digest)
        if result[kind] == digest:
            asset = load(kind, required=False)
            if asset is not None and digest == asset['raw_sha256']:
                result[kind] = asset['sha256']
    return result


def hashes():
    o4 = load('o4', required=False)
    return dict(no2=load('no2')['sha256'], o4=o4['sha256'] if o4 else None)


def representative(block, wavelengths, *, o4=True):
    """Band means or the interpolant of 0.1 nm cell means; all arithmetic FP64."""
    from .fine_spectrum import band_mean, check_block_asset

    result = {}
    for kind in ('no2', 'o4'):
        if kind == 'o4' and not o4:
            result[kind] = np.zeros_like(wavelengths, dtype='f8')
            continue
        asset = load(kind)
        if block is not None:
            saved = canonical_hashes(block.get('minor_absorber_sha256', {})).get(kind)
            check_block_asset(NO2.name if kind == 'no2' else O4_NAME, saved, asset['sha256'])
        if block is not None and block['mode'] == 'band':
            edges = block['bin_edges_nm']
            result[kind] = np.array([band_mean(asset['values'], a, b, asset['wavelength_nm'])
                                     for a, b in zip(edges[:-1], edges[1:])])
        else:
            result[kind] = np.interp(wavelengths, asset['wavelength_nm'], asset['values'])
    return result
