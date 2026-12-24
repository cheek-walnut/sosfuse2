"""A rule that several entries need is decided by one function; each entry must still refuse on its own."""

from types import SimpleNamespace

import numpy as np
import pytest

from sosfuse2.atmosphere import density, minor_absorbers, spectral
from sosfuse2.foundation import top
from sosfuse2.jobs import pipeline_payload, pipeline_tables
from sosfuse2.outputs.radiance_table import capture_rays
from sosfuse2.rays.shell_segments import frame
from sosfuse2.solve import configuration
from sosfuse2.solve.engine_core import Solver as Engine
from sosfuse2.solve.source_iteration import Solver

EXTERNAL = density.with_profile({}, z_km=density.grid(161), table=np.ones((161, 2)), mask=1)
VACUUM = top.Domain(120., .5, (120.,), 'vacuum')


@pytest.mark.parametrize('state', [{}, dict(density=dict(density.LEGACY)), EXTERNAL], ids=['none', 'exp8', 'external'])
@pytest.mark.parametrize('entry', [
    lambda state: configuration.execution_domain(dict(top_km=120), state),
    lambda state: density.build(state, VACUUM),
], ids=['settings', 'density'])
def test_extended_top_needs_named_us76_air(entry, state):
    with pytest.raises(ValueError, match='^E_SETTINGS_TOP: extended top requires'):
        entry(state)


@pytest.mark.parametrize('air', [None, 'unknown'])
@pytest.mark.parametrize('entry', [
    lambda air: top.resolve(dict(top_km=120, upper_air=air)),
    lambda air: density.build(dict(density=dict(density.DEFAULTS)), top.Domain(120., .5, (120.,), air)),
], ids=['settings', 'density'])
def test_upper_air_names(entry, air):
    with pytest.raises(ValueError, match='^E_SETTINGS_TOP: upper_air must be vacuum or us76_neff'):
        entry(air)


@pytest.mark.parametrize('entry', [
    lambda: configuration.check_queue_transport(dict(solar_refraction=True), [{}], persistent=True, gpu_lock=True),
    lambda: pipeline_payload.install_constants(
        SimpleNamespace(domain=top.Domain()), object(), {1: {}, 2: dict(solar_beams=[])}),
], ids=['queue', 'service'])
def test_persistent_service_refuses_refracted_beams(entry):
    with pytest.raises(ValueError, match='^E_REFRACTION_BACKEND: .*found persistent service$'):
        entry()


def spectral_block():
    return spectral.block(dict(spectral_mode='band', bin_edges_nm=[500., 540., 580.]), np.array([520., 560.]), True)


def test_block_of_another_asset():
    block = spectral_block()
    with pytest.raises(ValueError, match='^E_SPECTRAL_MISMATCH: assets/spectra_fine.json changed'):
        spectral.channel_weights(dict(block, asset_sha256='0' * 64), [520., 560.])
    for hashes in ({}, dict(no2='0' * 64)):
        with pytest.raises(ValueError, match=f'^E_SPECTRAL_MISMATCH: assets/{minor_absorbers.NO2.name} changed'):
            minor_absorbers.representative(dict(block, minor_absorber_sha256=hashes), np.array([520., 560.]), o4=False)


@pytest.mark.parametrize('count', [1, 14, 16])
def test_legacy_weights_need_their_bins(count):
    with pytest.raises(ValueError, match=f'^E_SPECTRAL_MISMATCH: {count} wavelengths for 15 spectral bins'):
        spectral.table_weights(None, np.linspace(400, 800, count))


def observer():
    s = object.__new__(Engine)
    s.W, s.solar, s.active = 2, np.array([.7, 1.1]), np.array([1, 0] * 2, 'i4')
    s.ctx = SimpleNamespace(b=SimpleNamespace(R=6371, sh=SimpleNamespace(
        OBS=0, old=SimpleNamespace(probe=SimpleNamespace(frame=frame)))))
    s.kernel = SimpleNamespace(xp=np, host=np.asarray, sync=lambda: None)
    s.geo = SimpleNamespace(ns=1, pack=lambda p, d, n: {'d': d.copy()})
    return s


ELEVATIONS, AZIMUTHS = np.meshgrid(np.arange(1., 5.), [0., 90., 180.], indexing='ij')


def replayed(paired, change):
    """Two solar rows replayed from two batches, after `change` edits the batches and their results."""
    s, hs = observer(), [1., -6.]
    batches, results = [], []
    for j, h in enumerate(hs):
        captured = capture_rays(s, h, ELEVATIONS, AZIMUTHS, np.empty(0))
        sizes = [len(raw['d']) for raw in captured]
        batches.append(dict(part=[j], captured=[captured]))
        results.append(np.ones((sum(sizes), 2, 2)) if paired else tuple(
            [np.ones((n, 2, 4), 'f4') for n in sizes] for _ in range(2)))
    change(batches, results)
    return pipeline_tables.replay_tables(s, dict(hs=hs, ee=ELEVATIONS, aa=AZIMUTHS, batches=batches), results)


def longer(result):
    if isinstance(result, np.ndarray):
        return np.concatenate([result, result[:1]])
    return result[0], [*result[1], result[1][0]]


def with_unused_pack(batches, results):
    """One more captured pack together with its result: only the query can tell that it never asked for it."""
    packs = batches[0]['captured'][0]
    if isinstance(results[0], np.ndarray):
        results[0] = np.concatenate([results[0], results[0][:len(packs[0]['d'])]])
    else:
        results[0] = tuple([*order, order[0]] for order in results[0])
    packs.append(packs[0])


COUNTS = dict(
    missing_batch=lambda batches, results: results.pop(),
    extra_batch=lambda batches, results: results.append(results[0]),
    unanswered_row=lambda batches, results: (batches.pop(), results.pop()),
    repeated_row=lambda batches, results: batches[1].update(part=[0]),
    unknown_row=lambda batches, results: batches[1].update(part=[2]),
    row_without_packs=lambda batches, results: batches[0]['part'].append(1),
    leftover_result=lambda batches, results: results.append(longer(results.pop())),
    unused_pack=with_unused_pack,
    uncaptured_pack=lambda batches, results: batches[0]['captured'][0].pop(),
)


@pytest.mark.parametrize('paired', [True, False], ids=['flat', 'packs'])
def test_table_replay_matches_captures_and_results(paired):
    assert replayed(paired, lambda batches, results: None).shape == (2, *ELEVATIONS.shape, 2)
    for name, change in COUNTS.items():
        with pytest.raises(RuntimeError, match='^E_REPLAY_COUNT:'):
            replayed(paired, change)
            pytest.fail(name)


@pytest.mark.parametrize('count', [-1, 0, 1])
def test_fixed_boxes_match_captures_and_results(count):
    s = observer()
    views = np.linspace(1., 7., 7)[:, None]
    s.boxes = lambda field, first, **hooks: s.query(-3., views, 0 * views, field, first=first, **hooks)

    def evaluate(s, raws, *_):
        values = [np.ones((len(raw['d']), 2, 4), 'f4') for raw in raws]
        return values[:count] if count < 0 else values + values[:count]

    solver = object.__new__(Solver)
    vars(solver).update(s=s, kernel=s.kernel, _box_rays=None, box_group=1, box_evaluate=evaluate)
    if count == 0:
        assert solver.boxes_fixed(np.empty(0, 'f4')).shape == (1, 7, 2)
        return
    with pytest.raises(RuntimeError, match='^E_REPLAY_COUNT:'):
        solver.boxes_fixed(np.empty(0, 'f4'))
