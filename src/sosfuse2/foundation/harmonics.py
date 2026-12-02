"""Dimensions of the real spherical-harmonic expansion and its source field."""


def count(L=32):
    if type(L) is not int or L not in (16, 24, 32):
        raise ValueError('E_SH_L: expected 16,24,32')
    return (L + 1) * (L + 2) // 2


def source_size(s):
    return 10 + count(getattr(getattr(s, 'kernel', None), 'L', 32)) * (
        2 if getattr(s, 'strato', None) is not None else 1
    )
