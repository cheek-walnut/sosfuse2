"""Check the layouts seen by the kernels without requiring a CuPy device."""

from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.solve.transport_constants import PHASE_BINS, upload_constants


def _inputs(flags):
    copies = []

    def asarray(values, **kwargs):
        result = np.asarray(values, **kwargs)
        copies.append(result)
        return result

    kernel = SimpleNamespace(flags=flags, xp=SimpleNamespace(asarray=asarray), ground_sh_l=0, L=16)
    constants = dict(
        W=1, h=np.zeros(2, 'f4'), chi=np.zeros(2, 'f4'), hr=np.zeros(2, 'f4'), ha=np.zeros(2, 'f4'),
        ext=np.zeros((5, 1), 'f4'), asca=np.array([0.375], 'f4'), sun_h=np.arange(10, dtype='f4')[::2],
        sun_col=np.zeros((5, 3), 'f4'), gm=np.zeros((4, 4, 1), 'f4'),
        goff=np.arange(5, dtype='i8'), gdir=np.zeros((4, 3), 'f4'), gval=np.zeros((4, 1), 'f4'),
        u=np.array([0.25, 0.75]), wu=np.array([0.5, 0.5]),
    )
    if 'TROPO_MIE' in flags:
        constants.update(tropo_lut=np.linspace(0., 1., PHASE_BINS + 1, dtype='f4'), tropo_bins=PHASE_BINS)
    if 'LAYERED_AIR' in flags:
        constants['layer_buffer'] = np.array([2., 0., 3., 80., 1., .1], 'f4')
    if 'AEROSOL_2L' in flags:
        constants['aer2'] = np.arange(7, dtype='f4') + 0.5
    return kernel, constants, copies


@pytest.mark.parametrize('flags', [(), ('TROPO_MIE',), ('AEROSOL_2L',), ('TROPO_MIE', 'AEROSOL_2L'), ('LAYERED_AIR',)])
def test_packed_constants_upload_once_per_array(flags):
    kernel, c, copies = _inputs(flags)
    device = upload_constants(kernel, None, c)
    assert len(copies) == len(device)
    assert all(row.flags.c_contiguous for row in copies)
    assert device['goff'].dtype == np.int64
    assert device['u'].dtype == device['wu'].dtype == np.float32
    np.testing.assert_array_equal(device['asca'], np.r_[c['asca'], c.get('tropo_lut', [])])
    tail = c.get('aer2', c.get('layer_buffer', []))
    np.testing.assert_array_equal(device['sun_h'], np.r_[c['sun_h'], tail])
    assert c['sun_h'].size == 5 and c['asca'].size == 1
    if 'LAYERED_AIR' in flags:
        assert set(kernel.device_layer_sha256) == {id(device['sun_h'])}


@pytest.mark.parametrize('flag,field,error', [
    ('TROPO_MIE', 'tropo_lut', 'E_TROPO_LUT_FLAGS'),
    ('AEROSOL_2L', 'aer2', 'E_AEROSOL_2L_FLAGS'),
    ('LAYERED_AIR', 'layer_buffer', 'E_LAYERS_FLAGS'),
])
def test_missing_tail_rejected_before_device_allocation(flag, field, error):
    kernel, c, copies = _inputs((flag,))
    del c[field]
    with pytest.raises(RuntimeError, match=f'^{error}'):
        upload_constants(kernel, None, c)
    assert not copies


@pytest.mark.parametrize('field,error', [('tropo_lut', 'E_TROPO_LUT_SHAPE'), ('aer2', 'E_AEROSOL_2L_SHAPE')])
def test_short_tail_rejected_before_device_allocation(field, error):
    kernel, c, copies = _inputs(('TROPO_MIE', 'AEROSOL_2L'))
    c[field] = c[field][:-1]
    with pytest.raises(ValueError, match=f'^{error}'):
        upload_constants(kernel, None, c)
    assert not copies
