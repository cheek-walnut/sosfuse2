"""Identity rules: which bytes of the package enter a signature or a cache key.

  input                       identity
  Python source (.py)         text without comments and docstrings (python_text)
  C, CUDA and Metal source (.c .cu .cpp .h .metal) text after line splicing, without comments (c_text)
  state dict                  the dict without note and label keys at its top level (state_identity)
  state/config JSON file      the document without note keys, states as above, key order kept (json_text)
  registered numeric asset   content without its documented provenance fields (asset_identity)
  everything else             raw bytes

Python. Comments and docstrings (the first statement of a module, class or function body when it is a plain string
constant) are deleted; then trailing blanks are stripped and empty lines dropped. String literals are kept byte for
byte, including a comment written inside an f-string replacement field. An empty line stays where the line before it
ends with a continuation backslash, because dropping it would join two logical lines. Everything else, including
indentation and spacing inside a line, is identity.

C/CUDA. The translation phase order is followed: backslash-newline pairs are removed first, then each comment becomes
one space; then trailing blanks are stripped and empty lines dropped. String and character literals and the header
name of an #include are kept. A quote without its closing quote on the same line keeps the rest of that line.
Spacing inside a line is identity, so a comment added or removed between two tokens of a line changes the identity
unless one space stands in its place; a comment at the end of a line or on lines of its own never does.

JSON. Keys named description, note, notes, note_* or *_note are dropped, except below a key that holds inputs of the
computation (VERBATIM_KEYS: settings, parameters, stratosphere, density), whose value is kept whole. A value under the
key `state` (dict) or `states` (list of dicts) is a state: only its top-level note keys and STATE_LABELS are dropped
and nothing below is touched, so a state reads the same from a file and from memory. Key order is identity;
whitespace is not.

Not identity: line numbers, the amount of trailing whitespace, empty lines, the text of comments and docstrings.
Input outside the supported forms is refused with E_IDENTITY_SOURCE and is never hashed as raw bytes instead.
Normalized hashes are prefixed with RULES; a change of these rules must change RULES so that every key built on them
changes with it. Compiler build keys (the NVRTC cache, the native library) use raw bytes and do not come from here.
"""

import copy
import hashlib
import json
import math
import os
import subprocess
import warnings
from pathlib import Path

from . import dependencies, paths
from .source_text import c_text, identity_error, python_text, utf8 as _utf8

RULES = 'sosfuse2-identity-2'

NOTE_KEYS = ('description', 'note', 'notes')
STATE_LABELS = ('group', 'role', 'holdout', 'out_of_axis_range', 'q2d_override')
VERBATIM_KEYS = ('settings', 'parameters', 'stratosphere', 'density')

SUFFIX_KINDS = {'.py': 'python', '.c': 'c', '.cu': 'c', '.cuh': 'c', '.cpp': 'c', '.h': 'c', '.metal': 'c'}


def is_note(key):
    """True for a key whose value is prose for readers and never an input of a computation."""
    return isinstance(key, str) and (key in NOTE_KEYS or key.startswith('note_') or key.endswith('_note'))


def state_identity(state):
    """Deep copy of a state dict without its top-level note keys and STATE_LABELS. Nested dicts are not touched and
    unknown keys stay, so a new key is identity until it is listed here."""
    return {key: copy.deepcopy(value) for key, value in state.items() if not is_note(key) and key not in STATE_LABELS}


def json_identity(doc):
    """Copy of a JSON document without its note keys. A dict under `state` and the dicts of a list under `states`
    become state_identity() of themselves and are not descended into; a value under one of VERBATIM_KEYS is copied
    whole. Key order is kept."""
    if isinstance(doc, dict):
        out = {}
        for key, value in doc.items():
            if is_note(key):
                continue
            if key in VERBATIM_KEYS:
                out[key] = copy.deepcopy(value)
            elif key == 'state' and isinstance(value, dict):
                out[key] = state_identity(value)
            elif key == 'states' and isinstance(value, list) and all(isinstance(item, dict) for item in value):
                out[key] = [state_identity(item) for item in value]
            else:
                out[key] = json_identity(value)
        return out
    if isinstance(doc, (list, tuple)):
        return [json_identity(item) for item in doc]
    return copy.deepcopy(doc)


def _json_document(raw, name):
    """Parse JSON without filtering, rejecting BOM, invalid UTF-8, duplicate keys and all non-finite numbers."""

    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f'repeated key {key!r}')
            out[key] = value
        return out

    def constant(token):
        raise ValueError(f'non-finite number {token}')

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            constant(token)
        return value

    text = _utf8(raw, name)
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float)
    except (ValueError, RecursionError) as exc:
        raise identity_error(name, f'JSON: {exc}') from None


def json_text(raw, name='<json>'):
    """Strictly parse all values before removing documentary fields."""
    return json.dumps(json_identity(_json_document(raw, name)), separators=(',', ':'), allow_nan=False)


_TEXT = {'python': python_text, 'c': c_text, 'json': json_text}
_MEMO = {}  # (kind, sha256 of the raw bytes) -> identity sha256; never keyed by path or mtime


def raw_sha(path):
    """Hash the bytes in a file, including tables too large to read into memory twice."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


# Only these asset fields are documentary. Unknown fields remain identity.
ASSET_NOTES = {
    'spectra_fine.json': (
        'definition',
        'wavelength_reference',
        'sources',
        'generator',
        'previous_sha256',
        'self_check',
    ),
    'spectra_fine_temperature.json': ('wavelength_reference', 'sources', 'generator', 'previous_sha256'),
    'temperature_usstd76.json': ('generator_sha256', 'formula_source'),
    'no2_afglus_profile.json': ('source', 'generator', 'semantics'),
    'no2_vandaele1998_fine.json': ('definition', 'wavelength_reference', 'self_check'),
    'o4_hitran2024_fine.json': ('definition', 'wavelength_reference', 'self_check'),
}
MINOR_ASSETS = ('no2_vandaele1998_fine.json', 'o4_hitran2024_fine.json')
# Raw digest -> content identity, measured from each published asset. Never infer equivalence from a filename.
ASSET_SUPERSEDED = {
    'spectra_fine.json': {
        'be7f9798ca8597b980273c12813834d159f720cd0211a3ca73d7f6715d5ac405': '452376079c9d9112b26ce653220045fd87efe37cef1cc5c61cac3261dc0e7622'
    },
    'spectra_fine_temperature.json': {
        'a809a5423c3752b5c19f4dd30b55bc1b4bb11a9ce146180579e0f1344dbd618b': '335b9ef0d38e880412c07a53bd1a7c6cf8afb0b40403799e1f9ce076a971c066'
    },
    'temperature_usstd76.json': {
        '98e83695b49ee3d183d4623281b0bad7669227f561de24f330d14afd655a49b8': 'c0e352ab1629f7d60db588dff7704d960083cce628e01f599252329096042927'
    },
    'no2_afglus_profile.json': {
        '52a09edf32a06f40149af67dde884313b4e780a38b0899a1c2fcee98005df029': 'f1a254c5f5710eff273c1d3989c277d656e7c03d07cdac020fa7fb2e8d29b928'
    },
    'no2_vandaele1998_fine.json': {
        '23bdb5fb1f8a2e99f968ad2d3ce8395c9e3190c0aa8fb2e30289beea37f0fb9e': '1a145d78ed28ac3f8dee88606ef29273355dc1ae06018255ee21f1fb0cdc4c5d'
    },
    'o4_hitran2024_fine.json': {
        'dea296e1303fb10704354224c1d9c879730e7b8f2ebda3ce8bafe0481c9454a5': '608097ca6536387dbe4b16dc8cf06c270c7f7e07cb83487298e01f8e63f7ea60'
    },
}


def asset_digest(name, digest):
    """Canonicalize a registered raw digest; unknown digests are preserved for exact comparison."""
    return ASSET_SUPERSEDED.get(name, {}).get(digest, digest) if isinstance(digest, str) else digest


def asset_identity(raw, name):
    """Content hash of numeric JSON bytes; raw_sha remains the byte-integrity hash.

    Arrays, units, formats and fields outside the documentary subtrees remain signed. Source descriptions and generator byte hashes do not
    describe the resulting computation. Minor-absorber source pins and generator rules_version remain signed.
    The frozen spectral reference is canonicalized, not discarded.
    """
    doc = _json_document(raw, name)
    for key in ASSET_NOTES[name]:
        doc.pop(key, None)
    if name in MINOR_ASSETS:
        gen = doc.get('generator', {})
        doc['generator'] = {k: v for k, v in gen.items() if k not in ('sha256', 'identity_sha256')}
        source = doc.get('source', {})
        doc['source'] = {
            k: v
            for k, v in source.items()
            if k
            not in (
                'name',
                'dataset',
                'page',
                'licence',
                'reference',
                'references',
                'url',
                'wavelength',
                'unit_conversion',
            )
        }
    if 'frozen_source_sha256' in doc:
        doc['frozen_source_sha256'] = asset_digest('spectra_fine.json', doc['frozen_source_sha256'])
    text = json.dumps(doc, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(f'{RULES}:asset-1:{name}\n{text}'.encode()).hexdigest()


def asset_sha(path):
    """Content identity for a registered numeric asset; raw SHA for other data files."""
    path = Path(path)
    raw = path.read_bytes()
    return asset_identity(raw, path.name) if path.name in ASSET_NOTES else hashlib.sha256(raw).hexdigest()


def asset_matches(name, recorded, raw):
    """Accept the actual bytes, their content identity, or a registered equivalent publication."""
    return recorded == hashlib.sha256(raw).hexdigest() or asset_digest(name, recorded) == asset_identity(raw, name)


def file_sha(path, kind=None):
    """Identity sha256 of a file. `kind` is 'python', 'c', 'json' or 'raw'; None picks it from the suffix
    (SUFFIX_KINDS, anything else is 'raw'). 'json' is never picked from the suffix: callers name states/settings;
    registered numeric assets use asset_sha instead.
    'raw' is the plain sha256 of the bytes; the other kinds hash RULES, the kind and the normalized text."""
    path = Path(path)
    if kind is None:
        kind = SUFFIX_KINDS.get(path.suffix, 'raw')
    if kind != 'raw' and kind not in _TEXT:
        raise ValueError(f'E_IDENTITY_KIND: unknown kind {kind!r}')
    return _content_sha(path.read_bytes(), kind, path)


def kernel_sha():
    """Keep the diagnostic identity of the complete translation unit."""
    return _content_sha(paths.kernel_bytes(), 'c', paths.PKG / 'backends/kernel.cu')


def _content_sha(raw, kind, path):
    digest = hashlib.sha256(raw).hexdigest()
    if kind == 'raw':
        return digest
    key = (kind, digest)
    if key not in _MEMO:
        text = _TEXT[kind](raw, paths.rel(path))
        _MEMO[key] = hashlib.sha256(f'{RULES}:{kind}\n'.encode() + text.encode('utf-8')).hexdigest()
    return _MEMO[key]


ACCEPTED_SOURCES = dependencies.files('accepted')
HOST_MODULES = dependencies.files('host_module')
DATA_ASSETS = tuple(name.removeprefix('assets/') for name in dependencies.files('asset'))
STATE_ASSETS = tuple(name.removeprefix('assets/') for name in dependencies.files('state_asset'))


def package_hashes():
    """Code and data hashes of the provenance format (docs/PROVENANCE_V3.md): package-relative keys ('sosfuse2/...')
    over the production modules (paths.PRODUCTION_MODULES, derived from foundation.dependencies.FILES), the CUDA and Metal kernels,
    the engine module, the host helpers, the native CPU sources and the data assets the engine reads. Values are
    file_sha(): sources and state files by their identity text, registered numeric assets by asset_sha. Every entry is
    a fixed name and a missing file is E_PACKAGE_FILE_MISSING, not a gap."""
    P = paths.PKG
    sources = paths.production_files()
    sources += [
        *(P / part for part in dependencies.COMPILED_SOURCES),
        *[P / n for n in ACCEPTED_SOURCES],
        *[P / n for n in HOST_MODULES],
    ]
    assets = [P / 'assets' / n for n in DATA_ASSETS]
    missing = [paths.rel(p) for p in sources + assets if not p.is_file()]
    if missing:
        raise RuntimeError(f'E_PACKAGE_FILE_MISSING: provenance inputs absent from the package: {missing}')
    hashes = {paths.rel(p): file_sha(p) for p in sources}
    hashes.update(
        {
            paths.rel(p): asset_sha(p)
            if p.name in ASSET_NOTES
            else file_sha(p, 'json' if p.name in STATE_ASSETS else 'raw')
            for p in assets
        }
    )
    return hashes


def package_info():
    """Version from the installed metadata when it describes this copy, the source version when the installed metadata belongs
    to another copy, and None in-tree without an install.

    Resolve the commit from SOSFUSE2_PACKAGE_COMMIT, then this copy's direct_url.json, then its git checkout.
    Return None for the commit if none of these sources identifies it.
    """
    from .version import __version__

    dist = None
    ver = None
    try:
        from importlib.metadata import PackageNotFoundError, distribution

        dist = distribution('sosfuse2')
        if Path(dist.locate_file('sosfuse2/__init__.py')).resolve() == (paths.PKG / '__init__.py').resolve():
            ver = dist.version
        else:
            ver = __version__
    except PackageNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001 - Installed metadata is optional, including provider-specific failures.
        warnings.warn(f'W_PACKAGE_METADATA: {type(exc).__name__}', RuntimeWarning, stacklevel=2)
    commit = os.environ.get('SOSFUSE2_PACKAGE_COMMIT') or None
    if commit is None and dist is not None:
        try:
            # Only when the metadata describes THIS copy of the package: an in-tree run (PYTHONPATH=src) next to an installed
            # sosfuse2 must not record the installed copy's commit.
            if Path(dist.locate_file('sosfuse2/__init__.py')).resolve() == (Path(paths.PKG) / '__init__.py').resolve():
                du = dist.read_text('direct_url.json')
                commit = ((json.loads(du).get('vcs_info') or {}).get('commit_id') or None) if du else None
        except Exception as exc:  # noqa: BLE001 - Fall back to Git if the metadata provider or its VCS record fails.
            warnings.warn(f'W_PACKAGE_METADATA: direct_url.json: {type(exc).__name__}', RuntimeWarning, stacklevel=2)
            commit = None
    if commit is None:
        try:
            top = subprocess.run(
                ['git', 'rev-parse', '--show-toplevel'], cwd=paths.PKG, capture_output=True, text=True, timeout=10
            )
            if (
                top.returncode == 0
                and (Path(top.stdout.strip()) / 'src/sosfuse2').resolve() == Path(paths.PKG).resolve()
            ):
                r = subprocess.run(
                    ['git', 'rev-parse', 'HEAD'], cwd=paths.PKG, capture_output=True, text=True, timeout=10
                )
                commit = r.stdout.strip() or None if r.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            commit = None
    return dict(package_version=ver, package_commit=commit)
