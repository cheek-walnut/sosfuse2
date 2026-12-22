"""Dimensions of the real spherical-harmonic expansion and its source field."""

POLARIZED_MODES = 21  # E and B modes of degrees 2 to 4, listed in foundation/spin2.py


def count(L=32):
    if type(L) is not int or L not in (16, 24, 32):
        raise ValueError('E_SH_L: expected 16,24,32')
    return (L + 1) * (L + 2) // 2


def degree_slices(L):
    """Mode indices grouped by degree. Each slice visits orders 0 through degree."""
    count(L)
    return tuple(slice(d * (d + 1) // 2, (d + 1) * (d + 2) // 2) for d in range(L + 1))


def mode_indices(L):
    """Degree and order arrays in the same triangular order as CUDA's LMTable."""
    import numpy as np

    count(L)
    return np.tril_indices(L + 1)


def eigen_by_sh(optics, L=32):
    """Broadcast each degree's scattering eigenvalue to all its azimuthal orders."""
    degrees, _ = mode_indices(L)
    return optics['eigen'][degrees]


def polarized_modes(s):
    """E and B modes per aerosol layer, zero unless the aerosols keep linear polarization."""
    return 0 if getattr(s, 'aerosol_polarization', None) is None else POLARIZED_MODES


def _slots(s, modes):
    """Ten tensor entries plus one harmonic plane per aerosol layer, then the polarized modes of each layer."""
    planes = 2 if getattr(s, 'strato', None) is not None else 1
    return 10 + (modes + polarized_modes(s)) * planes


def source_shape(s, wavelengths=None):
    """Field dimensions for a kernel chunk or a complete saved spectrum."""
    return s.geo.ns, _slots(s, s.kernel.K), s.W if wavelengths is None else wavelengths


def source_size(s, *, order=None):
    """Number of slots when sizing an allocation for a chosen harmonic order."""
    if order is None:
        order = getattr(getattr(s, 'kernel', None), 'L', 32)
    return _slots(s, count(order))
