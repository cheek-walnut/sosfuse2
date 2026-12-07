"""Build the airglow asset from the PALACE v1.0 data files.

Reads the three FITS tables distributed with PALACE v1.0 (Noll et al. 2025, https://doi.org/10.5281/zenodo.14064023,
data licence CC BY 4.0) and writes the part between 360 and 830 nm as one compressed NumPy archive. The numbers are
copied without change; lines and continuum samples outside the range are dropped, and the header values that the
model needs are stored next to the tables. Only the standard library and NumPy are used, so the FITS reader below
handles just what these files contain: binary tables with scalar columns.

    python tools/nightsky/build_airglow_asset.py <folder with the three FITS files> <output .npz>
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

LOW_NM, HIGH_NM = 360.0, 830.0
FORMATS = {'D': '>f8', 'E': '>f4', 'J': '>i4', 'I': '>i2', 'K': '>i8'}


def read_table(path):
    """Return (header, columns) of the first binary table extension."""
    data = Path(path).read_bytes()
    pos, found = 0, None
    while pos < len(data):
        header = {}
        while True:
            block = data[pos:pos+2880]
            if len(block) != 2880:
                raise ValueError(f'E_FITS_HEADER: truncated header or missing END in {path}')
            pos += 2880
            cards = [block[i:i+80].decode('ascii') for i in range(0, 2880, 80)]
            for card in cards:
                key = card[:8].strip()
                if card[8:10] == '= ':
                    value = card[10:]
                    if value.lstrip().startswith("'"):
                        value = value.split("'")[1].strip()
                    else:
                        value = value.split('/')[0].strip()
                    header[key] = value
            if any(card.startswith('END') and not card[3:].strip() for card in cards):
                break
        naxis = int(header.get('NAXIS', 0))
        size = 0
        if naxis:
            size = abs(int(header['BITPIX'])) // 8
            for axis in range(1, naxis+1):
                size *= int(header[f'NAXIS{axis}'])
            size += int(header.get('PCOUNT', 0))
        if header.get('XTENSION') == 'BINTABLE':
            found = header, data[pos:pos+size]
            break
        pos += (size+2879) // 2880*2880
    if found is None:
        raise ValueError(f'E_FITS_TABLE: {path}')
    header, raw = found
    fields = []
    for i in range(1, int(header['TFIELDS'])+1):
        form = header[f'TFORM{i}']
        code, count = form[-1], form[:-1]
        if code == 'A':
            dtype = f'S{int(count or 1)}'
        elif code in FORMATS and count in ('', '1'):
            dtype = FORMATS[code]
        else:
            raise ValueError(f'E_FITS_COLUMN: {form}')
        fields.append((header[f'TTYPE{i}'], dtype))
    table = np.frombuffer(raw, dtype=np.dtype(fields), count=int(header['NAXIS2']))
    if table.dtype.itemsize != int(header['NAXIS1']):
        raise ValueError('E_FITS_ROW')
    return header, table


def main(source, output):
    source = Path(source)
    files = {name: source/f'palace_{name}.fits' for name in ('lines', 'cont', 'var')}
    lines_h, lines = read_table(files['lines'])
    cont_h, cont = read_table(files['cont'])
    var_h, var = read_table(files['var'])

    classes = [var_h[f'VARID{i:02d}'] for i in range(1, int(var_h['NVARID'])+1)]
    index = {name: i for i, name in enumerate(classes)}

    lam = lines['lam']*1000.0
    keep = (lam >= LOW_NM) & (lam <= HIGH_NM)
    line_class = np.array([index[v.decode().strip()] for v in lines['varID'][keep]], dtype=np.uint8)

    clam = cont['lam']*1000.0
    ckeep = (clam >= LOW_NM-1e-9) & (clam <= HIGH_NM+1e-9)
    step = np.diff(clam[ckeep])
    if not np.allclose(step, step[0], rtol=0, atol=1e-7):
        raise ValueError('E_CONTINUUM_GRID')
    ncont = int(cont_h['NCONT'])

    np.savez_compressed(
        output,
        line_wavelength_vacuum_nm=lam[keep].astype('f8'),
        line_intensity_R=lines['I'][keep].astype('f8'),
        line_transmission=lines['trans'][keep].astype('f4'),
        line_water_fraction=lines['fH2O'][keep].astype('f4'),
        line_layer_km=lines['hlayer'][keep].astype('f4'),
        line_class=line_class,
        continuum_start_vacuum_nm=np.float64(clam[ckeep][0]),
        continuum_step_nm=np.float64(round(float(step[0]), 6)),
        continuum_R_per_nm=np.stack([cont[f'fcont{i}'][ckeep] for i in range(1, ncont+1)]).astype('f4'),
        continuum_transmission=cont['trans'][ckeep].astype('f4'),
        continuum_water_fraction=cont['fH2O'][ckeep].astype('f4'),
        continuum_class=np.array([index[cont_h[f'VARID{i}']] for i in range(1, ncont+1)], dtype=np.uint8),
        continuum_layer_km=np.array([float(cont_h[f'HLAYER{i}']) for i in range(1, ncont+1)], dtype='f4'),
        classes=np.array(classes),
        month=var['mbin'].astype('i2'),
        local_time_bin=var['tbin'].astype('i2'),
        local_time_h=var['cLT'].astype('f4'),
        night_weight=var['wbin'].astype('f4'),
        relative_intensity=np.stack([var[f'rI_{c}'] for c in classes]).astype('f4'),
        solar_cycle_per_MJy=np.stack([var[f'SCE_{c}'] for c in classes]).astype('f4'),
        reference_solar_flux_sfu=np.float64(var_h['SRF0']),
        reference_water_mm=np.float64(lines_h['PWV0']),
        source_sha256=np.array([hashlib.sha256(files[k].read_bytes()).hexdigest() for k in ('lines', 'cont', 'var')]),
    )
    print(f'lines {int(keep.sum())}, continuum samples {int(ckeep.sum())}, classes {len(classes)}; '
          f'reference flux {var_h["SRF0"]} sfu, reference water {lines_h["PWV0"]} mm')


if __name__ == '__main__':
    main(*sys.argv[1:3])
