"""Linear polarization tables that accompany the two packaged scalar Mie tables.

For every wavelength of the scalar table the output holds the P12 element of the mean-one scattering matrix on an
angular grid, and for degrees 2 to 4 the coefficients that scatter the modes of foundation/spin2.py:

    I' = a I + beta E,   E' = beta I + alpha_e E,   B' = alpha_b B
    beta = 1/2 int P12 d(l,0,2) dmu
    alpha_e, alpha_b = 1/4 int [(P22 + P33) d(l,2,2) +- (P22 - P33) d(l,2,-2)] dmu

The size and angle integrals and the normalization are those of generate_tropo_optics.py and generate_strato_optics.py.
Each run also integrates P11 and compares its Legendre coefficients with the scalar table, whose SHA-256 the
output records. The solver accepts a polarization table only together with that scalar table.
usage: python -m sosfuse2.asset_tools.generate_aerosol_polarization {tropo,strato} --out FILE [--jobs 4]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sosfuse2.asset_tools import generate_strato_optics, generate_tropo_optics as tropo
from sosfuse2.asset_tools.mie import efficiencies, scattering_matrix
from sosfuse2.foundation import spin2

SCALAR = dict(tropo=tropo.DEFAULT, strato=generate_strato_optics.DEFAULT)
CHI_TOL = 1e-6


def _jacobi(n, a, b, x):
    p = [np.ones_like(x), (a + 1) + (a + b + 2) * (x - 1) / 2]
    for k in range(2, n + 1):
        c = 2 * k + a + b
        p.append(
            ((c - 1) * (c * (c - 2) * x + a * a - b * b) * p[-1] - 2 * (k + a - 1) * (k + b - 1) * c * p[-2])
            / (2 * k * (k + a + b) * (c - 2))
        )
    return p[n]


def rotation_functions(degree, mu):
    """Wigner d(l,0,2), d(l,2,2) and d(l,2,-2) for degrees 2 to 4."""
    second = {2: 3 + 0 * mu, 3: 15 * mu, 4: (105 * mu * mu - 15) / 2}[degree]
    norm = math.sqrt((degree + 2) * (degree + 1) * degree * (degree - 1))
    return (
        second * (1 - mu * mu) / norm,
        ((1 + mu) / 2) ** 2 * _jacobi(degree - 2, 0, 4, mu),
        ((1 - mu) / 2) ** 2 * _jacobi(degree - 2, 4, 0, mu),
    )


def coefficients(mu, weight, p12, p22, p33):
    """beta, alpha_e and alpha_b at [degree - 2]. The weights integrate over mu in [-1, 1]."""
    rows = []
    for degree in range(2, spin2.MAX_DEGREE + 1):
        d02, plus, minus = rotation_functions(degree, mu)
        same = weight @ ((p22 + p33) * plus) / 4
        cross = weight @ ((p22 - p33) * minus) / 4
        rows.append((weight @ (p12 * d02) / 2, same + cross, same - cross))
    return np.array(rows).T


def _tropo_sizes(wavelength_nm):
    lam = wavelength_nm * 1e-3
    r, wr = tropo.size_grid(lam)
    for mode in tropo.MODES:
        ls = mode['sigma_log10'] * math.log(10)
        number = mode['N'] / (math.sqrt(2 * math.pi) * ls) * np.exp(
            -0.5 * ((np.log(r) - math.log(mode['r_wet'])) / ls) ** 2) * wr
        yield from ((x, n, tropo.index(mode)) for x, n in zip(r, number) if n >= 1e-300)


def _strato_sizes(wavelength_nm):
    t, wt = np.polynomial.legendre.leggauss(1024)
    t = t * 9
    number = wt * 9 * np.exp(-t * t / 2) / math.sqrt(2 * math.pi)
    yield from ((r, n, 1.43 + 0j) for r, n in zip(0.08 * np.exp(math.log(1.6) * t), number))


def ensemble(name, wavelength_nm):
    """Matrix of the size distribution on the quadrature and output angles."""
    grid = tropo.output_grid()
    theta, weight = tropo.quadrature()
    if name == 'strato':
        mu, weight = np.polynomial.legendre.leggauss(512)
    else:
        mu = np.cos(theta)
    angles = np.r_[mu, np.cos(np.deg2rad(grid))]
    total, matrix = 0.0, np.zeros((3, len(angles)))
    for r, number, index in (_tropo_sizes if name == 'tropo' else _strato_sizes)(wavelength_nm):
        x = 2 * math.pi * r / (wavelength_nm * 1e-3)
        _, qs, _, a, b = efficiencies(x, index)
        area = number * math.pi * r * r * qs
        f11, f12, f33, _ = scattering_matrix(angles, x, qs, a, b)
        matrix += area * np.stack([f11, f12, f33])
        total += area
    f11, f12, f33 = matrix / total
    n = len(mu)
    legendre = np.polynomial.legendre.legvander(mu, 32)
    chi = (weight * f11[:n]) @ legendre / 2 * (2 * np.arange(33) + 1)
    beta, alpha_e, alpha_b = coefficients(mu, weight, f12[:n], f11[:n], f33[:n])
    return dict(wavelength_nm=wavelength_nm, chi=chi, beta=beta, alpha_e=alpha_e, alpha_b=alpha_b, p12=f12[n:])


def build(name, jobs):
    raw = SCALAR[name].read_bytes()
    scalar = json.loads(raw)
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(partial(ensemble, name), scalar['wavelengths_nm']))
    error = max(float(np.max(abs(row['chi'] - old['chi_l'][:33]))) for row, old in zip(rows, scalar['rows'], strict=True))
    if error > CHI_TOL:
        raise ValueError(f'E_POL_ASSET: P11 differs from the scalar table by {error:.2e}')
    return dict(
        version=1,
        scalar_table=SCALAR[name].name,
        scalar_sha256=hashlib.sha256(raw).hexdigest(),
        convention='P12 of the mean-one matrix, Q parallel minus perpendicular to the scattering plane; '
        'coefficients at degrees 2, 3, 4',
        checks=dict(chi_max_absolute=error),
        wavelengths_nm=scalar['wavelengths_nm'],
        theta_deg=tropo.output_grid().tolist(),
        rows=[
            dict(
                wavelength_nm=row['wavelength_nm'],
                **{key: [float('%.12g' % x) for x in row[key]] for key in ('beta', 'alpha_e', 'alpha_b')},
                p12=[float('%.7g' % x) for x in row['p12']],
            )
            for row in rows
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('table', choices=tuple(SCALAR))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    result = build(a.table, a.jobs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    print(json.dumps(result['checks']))


if __name__ == '__main__':
    main()
