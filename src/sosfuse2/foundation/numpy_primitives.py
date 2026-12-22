"""Recognize the built-in NumPy operations and geometry domain used by native loops."""

import numpy as np

from .top import Domain

_LEGENDRE = np.polynomial.legendre
LEGGAUSS = _LEGENDRE.leggauss if getattr(_LEGENDRE.leggauss, '__globals__', None) is vars(_LEGENDRE) else None


# Native loops replace these numerical operations only for the ordinary NumPy backend.
_NUMPY = np


def _numpy_export(name):
    """An override already installed during import is not a numerical primitive."""
    fn = getattr(np, name)
    namespace = getattr(fn, '__globals__', {})
    if not isinstance(namespace, dict):
        return None
    owner = namespace.get('__name__', getattr(fn, '__module__', type(fn).__module__))
    if (isinstance(owner, str) and owner.partition('.')[0] == 'numpy'
            and getattr(fn, '__name__', None) == ('absolute' if name == 'abs' else name)):
        return fn
    return None


_NUMPY_BINDINGS = tuple((name, _numpy_export(name)) for name in (
    'abs', 'arange', 'arcsinh', 'array', 'asarray', 'broadcast_to', 'clip', 'column_stack', 'cumsum',
    'all', 'ascontiguousarray', 'empty', 'require', 'float64', 'diff', 'exp', 'finfo', 'flatnonzero', 'full', 'hypot', 'interp', 'isfinite', 'linspace',
    'max', 'maximum', 'minimum',
    'any', 'ndim', 'shape', 'sort', 'sqrt', 'square', 'stack', 'sum', 'where', 'zeros', 'zeros_like',
))
DOMAIN = Domain
_DOMAIN_PROPERTIES = (Domain.extra_shells, Domain.air_end, Domain.lower_end, Domain.identity)


def standard_numpy(module):
    """Check that native integration can assume the built-in numpy behavior."""
    return (module is _NUMPY and np.inf == float('inf')
            and all(fn is not None and getattr(module, name) is fn for name, fn in _NUMPY_BINDINGS))


def standard_domain(domain):
    """Check that native integration can assume the built-in domain behavior."""
    return (type(domain) is DOMAIN and Domain is DOMAIN
            and all(a is b for a, b in zip((Domain.extra_shells, Domain.air_end, Domain.lower_end, Domain.identity),
                                        _DOMAIN_PROPERTIES)))


_standard_domain = standard_domain
