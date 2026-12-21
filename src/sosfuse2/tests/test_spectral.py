#!/usr/bin/env python3
"""Spectral sampling modes (spectral.py): CPU checks.

  (default)  unit checks: legacy settings unchanged, band = bin integral, point = monochromatic, edge/mode errors,
             weights split invariance (§4-3), provenance vs assets/spectra.json (§4-4), `record_format` keys and hashes
  --runs     reduced NumPy solves (clear_33, 3 wavelengths) through jobs.run_state:
               legacy     compare the table against the archived reference within tolerance (§6-3)
               E          band with E of bin 1 doubled: that wavelength x2, the others unchanged (within tolerance) (§4-1)
               sigma      band with sigma of bin 1 x1.5: the other wavelengths unchanged (within tolerance) (§4-2)
               cache      legacy then band on one work root (geometry/attach/column caches kept) == band on a fresh root (§4-6),
                          without and with --stratosphere on (explicit off fixture; attach cache hit)
               n>15       16 band wavelengths (2 chunks): M3 extra-elevation row from the stored source == direct run row
usage: python -B -m sosfuse2.tests.test_spectral [--runs --out <dir> --jobs 4]
"""

import argparse, json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
from sosfuse2.foundation import paths
from sosfuse2.checks import testkit
from sosfuse2.atmosphere import spectral as SP
from sosfuse2.jobs import run_state as V3

CUR = paths.SRC  # 'current tree' marker for run(): the installed package
from sosfuse2.checks.numerical_checks import within_tol
FAILS = []
ON = ('--stratosphere', 'on')  # attach cache in use; run() supplies an explicit off fixture


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (' ' + detail if detail else ''), flush=True)
    if not ok:
        FAILS.append(name)


def settings(raw, tmp):
    path = None
    if raw is not None:
        path = Path(tmp) / 's.json'
        path.write_text(json.dumps(raw))
    return V3.settings_for(SimpleNamespace(reduced=False, settings_json=path))


def expect(code, fn):
    try:
        fn()
    except ValueError as e:
        return str(e).startswith(code)
    return False


def units():
    with tempfile.TemporaryDirectory() as tmp:
        base = settings({'spectral_mode': 'legacy'}, tmp)
        check(
            'legacy: explicit legacy adds no spectral key, 15-point linspace grid',
            'spectral' not in base and base['wavelengths_nm'] == (360 + (np.arange(15) + 0.5) * 470 / 15).tolist(),
        )
        prod = settings(None, tmp)
        check(
            'product default {} = band BM45 (45 bins, SP.PRODUCT_EDGES, midpoints)',
            settings({}, tmp) == prod
            and prod['spectral']['mode'] == 'band'
            and prod['spectral']['bin_edges_nm'] == SP.PRODUCT_EDGES
            and prod['wavelengths_nm'] == SP.PRODUCT['wavelengths_nm']
            and len(prod['wavelengths_nm']) == 45,
        )
        check(
            'product default ozone = A′ profile_mean, resolved per state',
            prod['spectral']['ozone_temperature'] == 'profile_mean' and 'ozone_column' not in prod['spectral'],
        )
        fixed = settings({'ozone_temperature': '233K'}, tmp)
        check(
            'ozone_temperature 233K keeps the fixed column on BM45',
            fixed['wavelengths_nm'] == prod['wavelengths_nm']
            and fixed['spectral']['ozone_column'] == 'ozone_233K'
            and fixed['spectral']['bin_edges_nm'] == SP.PRODUCT_EDGES,
        )
        temp = settings({'ozone_temperature_K': 213}, tmp)
        check(
            'temperature-only settings preserve 213 K on BM45',
            temp['wavelengths_nm'] == prod['wavelengths_nm']
            and temp['spectral'] == dict(fixed['spectral'], ozone_column='ozone_213K'),
        )
        check(
            'E_SPECTRAL_MODE: wavelengths or bins changed without a mode',
            expect('E_SPECTRAL_MODE', lambda: settings({'wavelengths': 30}, tmp))
            and expect('E_SPECTRAL_MODE', lambda: settings({'bin_edges_nm': SP.PRODUCT_EDGES}, tmp)),
        )
        red = V3.settings_for(SimpleNamespace(reduced=True, settings_json=None))
        check('reduced smoke grid stays legacy 550 nm', 'spectral' not in red and red['wavelengths_nm'] == [550.0])
        band = settings({'spectral_mode': 'band', 'wavelengths': 40}, tmp)['spectral']
        point = settings({'spectral_mode': 'point', 'wavelengths': 40}, tmp)['spectral']
        check('band default bins linspace(360,830,41)', np.array_equal(band['bin_edges_nm'], np.linspace(360, 830, 41)))
        check(
            'E_SPECTRAL_EDGES explicit wavelengths without edges',
            expect(
                'E_SPECTRAL_EDGES',
                lambda: settings({'spectral_mode': 'band', 'wavelengths': 2, 'wavelengths_nm': [500.0, 600.0]}, tmp),
            ),
        )
        check(
            'E_SPECTRAL_EDGES wavelength outside its bin',
            expect(
                'E_SPECTRAL_EDGES',
                lambda: settings(
                    {
                        'spectral_mode': 'band',
                        'wavelengths': 2,
                        'wavelengths_nm': [500.0, 600.0],
                        'bin_edges_nm': [400.0, 550.0, 580.0],
                    },
                    tmp,
                ),
            ),
        )
        check(
            'E_SPECTRAL_MODE / E_SPECTRAL_OZONE_T',
            expect('E_SPECTRAL_MODE', lambda: settings({'spectral_mode': 'bands'}, tmp))
            and expect(
                'E_SPECTRAL_MODE', lambda: settings({'spectral_mode': 'legacy', 'ozone_temperature_K': 213}, tmp)
            )
            and expect(
                'E_SPECTRAL_OZONE_T', lambda: settings({'spectral_mode': 'band', 'ozone_temperature_K': 240}, tmp)
            ),
        )
        state = json.loads((paths.ASSETS / 'states_v2.json').read_text())['states'][0]
        sig = {
            k: V3.signed_record(state, c, 'numpy', False, 'depolarizing')
            for k, c in (
                ('legacy', base),
                ('band', settings({'spectral_mode': 'band'}, tmp)),
                ('point', settings({'spectral_mode': 'point'}, tmp)),
                ('band213', settings({'spectral_mode': 'band', 'ozone_temperature_K': 213}, tmp)),
            )
        }
        check(
            'record: asset hash only off legacy, four distinct signatures',
            'assets/spectra_fine.json' not in sig['legacy'][1]
            and all('assets/spectra_fine.json' in sig[k][1] for k in ('band', 'point', 'band213'))
            and len({v[0] for v in sig.values()}) == 4,
        )
    A = SP.asset()
    wl = 360 + (np.arange(40) + 0.5) * 470 / 40
    s_b, e_b = SP.representative(band, wl)
    fine = np.linspace(360, 830, 470_001)  # 0.001 nm, linear interpolant of the asset
    dense = lambda y, lo, hi: (
        np.trapezoid(np.interp(f := fine[(fine >= lo - 1e-9) & (fine <= hi + 1e-9)], A['wl'], y), f) / (hi - lo)
    )
    e = band['bin_edges_nm']
    ref = np.array([dense(A['solar'], lo, hi) for lo, hi in zip(e[:-1], e[1:])])
    check(
        'band E = bin integral of the asset interpolant',
        np.max(abs(e_b / ref - 1)) < 1e-6,
        '%.2e' % np.max(abs(e_b / ref - 1)),
    )
    s_p, e_p = SP.representative(point, wl)
    dense_wl = np.sort(np.r_[wl, 360 + np.arange(41) * 470 / 40])
    s_p2, e_p2 = SP.representative(point, dense_wl)
    at = np.searchsorted(dense_wl, wl)
    check(
        'point: asset values, unchanged by a denser grid',
        within_tol(e_p, np.interp(wl, A['wl'], A['solar']))
        and within_tol(s_p, np.interp(wl, A['wl'], A['ozone_233K']))
        and within_tol(s_p2[at], s_p)
        and within_tol(e_p2[at], e_p),
    )
    # §4-3 split invariance: R = 1 -> L_i = E_rep,i, so sum_i W_ic L_i = K int c E over the union of bins
    for mode in ('band', 'point'):
        b15 = dict(band if mode == 'band' else point, bin_edges_nm=np.linspace(360, 830, 16).tolist())
        w15 = 360 + (np.arange(15) + 0.5) * 470 / 15
        e30 = np.sort(np.r_[b15['bin_edges_nm'], w15])  # each bin split at l_i
        w30 = (e30[:-1] + e30[1:]) / 2
        b30 = dict(b15, bin_edges_nm=e30.tolist())
        x15 = SP.representative(b15, w15)[1] @ SP.channel_weights(b15, w15)
        x30 = SP.representative(b30, w30)[1] @ SP.channel_weights(b30, w30)
        check(
            f'§4-3 split invariance ({mode}) XYZS',
            np.max(abs(x30 / x15 - 1)) < 1e-12,
            '%.1e' % np.max(abs(x30 / x15 - 1)),
        )
    # Provenance (the check uses the pre-relabel columns):
    # the vacuum-axis ozone columns the builder makes before the air relabel vs assets/spectra.json [l, l+10) means, and the
    # solar checks (TSIS-1 HSRS: Jacobian energy, column integral, BM45 vs the HSRS p1nm product). With the
    # gitignored sources present the builder is rerun (its columns must match the asset within the 7-digit rounding);
    # without them the self-check the builder stored in the asset is read.
    doc = json.loads(SP.ASSET.read_text())
    sc = doc['self_check']
    inputs = testkit.research_inputs('spectral') if testkit.sky_sos_root() is not None else None
    raw = testkit.sky_sos_optional(inputs['ozone_raw']) if inputs is not None else None
    hsrs = testkit.sky_sos_optional(inputs['solar_raw']) if inputs is not None else None
    if raw is not None and hsrs is not None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            'build_spectra_fine', testkit.sky_sos(inputs['builder'])
        )
        B = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(B)
        H = B.read_hsrs(hsrs)
        cols = B.columns(H, B.read_serdyuchenko(raw))
        sc = B.provenance(cols, H)
        # tol, not bytes: prepared inputs compare at rtol 1e-6; 6e-7 = 7-digit rounding
        check(
            '§4-4 builder rerun reproduces the asset columns (rtol 6e-7)',
            all(
                np.allclose(cols[k], doc[k], rtol=6e-7, atol=0)
                for k in ('solar', 'ozone_213K', 'ozone_233K', 'ozone_253K')
            ),
        )
        st, rt = doc['self_check']['solar'], sc['solar']
        check(
            '§4-4 recomputed solar self-check equals the stored one (rtol 1e-6)',
            all(
                np.isclose(rt[k], st[k], rtol=1e-6, atol=1e-15)
                for k in ('jacobian_energy_relative', 'integral_360_840_relative', 'vacuum_domain_max_relative')
            )
            and np.isclose(rt['bm45_vs_p1nm']['max_relative'], st['bm45_vs_p1nm']['max_relative'], rtol=1e-6, atol=0),
        )
    else:
        print('§4-4: raw Serdyuchenko or HSRS file absent (gitignored), reading the stored self-check')
    ro = sc['ozone_vacuum_233K']
    # l = 360: the full 0.01 nm source integral itself is 0.99824 x the old value (old table provenance), not a sampling error.
    check(
        '§4-4 provenance vacuum ozone 370-820 in 0.999-1.001, 360 in 0.998-1.001',
        0.999 < ro['ratio_370_820'][0] and ro['ratio_370_820'][1] < 1.001 and 0.998 < ro['ratio_360'] < 1.001,
        f"{ro['ratio_370_820'][0]:.5f}..{ro['ratio_370_820'][1]:.5f}, 360 {ro['ratio_360']:.5f}",
    )
    ss = sc['solar']
    check(
        '§4-4 solar (HSRS): Jacobian energy 1e-12, column integral 2e-5, BM45 vs p1nm 2e-3, vacuum-domain cell means 6e-7',
        abs(ss['jacobian_energy_relative']) <= 1e-12
        and abs(ss['integral_360_840_relative']) <= 2e-5
        and ss['bm45_vs_p1nm']['max_relative'] <= 2e-3
        and ss['vacuum_domain_max_relative'] <= 6e-7,
        f"energy {ss['jacobian_energy_relative']:.1e}, integral {ss['integral_360_840_relative']:.2e}, p1nm max {ss['bm45_vs_p1nm']['max_relative']:.2e}, "
        f"vacuum {ss['vacuum_domain_max_relative']:.2e}",
    )
    check(
        '§4-4 solar source is the pinned TSIS-1 HSRS V2',
        doc['sources']['solar']['sha256'] == 'ac751973cbe95ab7a604a8781912d8496f65b4e94a81fab2d412a4857fe37a3e'
        and 'c2022-11-30' in doc['sources']['solar']['version']
        and 'cell mean' in doc['units']['solar'],
    )
    check(
        'D1 axis declared air',
        doc['wavelength_reference'].startswith('air')
        and doc['sources']['solar']['wavelength_reference'].startswith('air')
        and doc['sources']['ozone']['wavelength_reference'].startswith('air'),
    )
    # The consumer checks that the wavelength count matches the state's settings.
    if inputs is not None:
        import importlib.util

        spec = importlib.util.spec_from_file_location('bake_run', testkit.sky_sos(inputs['bake_checker']))
        BR = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(BR)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            z = dict(
                radiance=np.ones((25, 100, 180, 30), 'f4'),
                wavelength_nm=np.arange(30, dtype='f4'),
                solar_elevation_deg=np.zeros(25, 'f4'),
                view_elevation_deg=np.zeros(100, 'f4'),
                relative_azimuth_deg=np.zeros(180, 'f4'),
                units=np.array('x'),
            )
            np.savez(d / 'table.npz', **z)
            ok_none = BR.check_table(d / 'table.npz')[0]
            (d / 'meta.json').write_text(json.dumps(dict(settings=dict(wavelengths_nm=list(range(30))))))
            ok30 = BR.check_table(d / 'table.npz')[0]
            (d / 'meta.json').write_text(json.dumps(dict(settings=dict(wavelengths_nm=list(range(15))))))
            ok15 = BR.check_table(d / 'table.npz')[0]
        check(
            'bake_run.check_table: 30-wavelength table passes with its 30-wavelength settings only',
            ok30 and not ok15 and not ok_none,
        )
    else:
        print(f'bake table checker unavailable ({testkit.ENV} unset), skipped')
    other = dict(band, mode='point')
    check(
        'check_same_spectral: equal passes, mode/legacy mismatch refused',
        SP.check_same_spectral(band, dict(band)) is None
        and SP.check_same_spectral(None, None) is None
        and expect('E_SPECTRAL_MISMATCH', lambda: SP.check_same_spectral(band, other))
        and expect('E_SPECTRAL_MISMATCH', lambda: SP.check_same_spectral(None, band)),
    )


CHILD = r'''
import sys,json
from pathlib import Path
sys.path[:0]=[sys.argv[1]]
from sosfuse2.atmosphere import spectral as SP
from sosfuse2.jobs import run_state as V3
kind,k=sys.argv[2],1
if kind!='none':
    orig=SP.spec_table
    def patched(b,w,state=None):
        t=orig(b,w,state);key={'E':'solar','sigma':'ozone'}[kind];t[key][k]*= {'E':2.,'sigma':1.5}[kind];return t
    SP.spec_table=patched
sys.argv=[sys.argv[0]]+sys.argv[3:];V3.main()
'''


def run(tree, work, out_name, raw, kind='none', extra=(), *, legacy_runner=None):
    s = Path(work).parent / f'{Path(work).name}.{out_name}.settings.json'
    s.write_text(json.dumps(raw))
    states = s.with_suffix('.states.json')
    state = json.loads((paths.ASSETS / 'states_v2.json').read_text())['states'][0]
    state['stratosphere']['status'] = 'unsupported'  # legacy comparison and off/on cache coverage
    states.write_text(json.dumps(dict(version=2, states=[state])))
    args = [
        '--states',
        str(states),
        '--id',
        'clear_33',
        '--out-name',
        out_name,
        '--work-root',
        str(work),
        '--backend',
        'numpy',
        '--reduced',
        '--settings-json',
        str(s),
        *extra,
    ]
    if Path(tree) == CUR:
        cmd, cwd = [sys.executable, '-B', '-c', CHILD, str(paths.SRC), kind] + args, paths.SRC
    else:
        cmd, cwd = (
            [sys.executable, '-B', str(Path(tree) / legacy_runner)] + args,
            Path(tree) / 'scripts',
        )  # legacy layout
    log = Path(work).parent / f'{Path(work).name}.{out_name}.log'
    with log.open('w') as f:
        rc = subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'{out_name}: exit {rc}, see {log}')
    with np.load(Path(work) / 'out' / out_name / 'table.npz') as z:
        return z['radiance'].copy()


def load_hs(work, name):
    with np.load(Path(work) / 'out' / name / 'table.npz') as z:
        return z['solar_elevation_deg'].astype(float)


def runs(out, jobs):
    root = testkit.sky_sos_root()
    if root is None:
        raise SystemExit(f'E_SKY_SOS_ROOT: --runs needs the research checkout ({testkit.ENV})')
    inputs = testkit.research_inputs('spectral')
    commit = inputs.get('legacy_commit')
    if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', commit):
        raise ValueError('E_SKY_SOS_RECORD: --runs requires a full legacy_commit hash')
    archive_paths = inputs['legacy_archive']
    legacy_runner = inputs['legacy_runner']
    out = Path(out)
    if (out.exists() or out.is_symlink()) and not out.is_dir():
        raise SystemExit(f'E_SPECTRAL_OUT_NOT_DIRECTORY: {out}')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f'E_SPECTRAL_OUT_NOT_EMPTY: {out}')
    tree = out / 'legacy_tree'
    tree.mkdir()
    with subprocess.Popen(
        ['git', '-C', str(root), 'archive', commit, *archive_paths], stdout=subprocess.PIPE
    ) as archive:
        try:
            subprocess.run(['tar', '-x', '-C', str(tree)], stdin=archive.stdout, check=True)
        finally:
            archive.stdout.close()
        if archive.wait():
            raise subprocess.CalledProcessError(archive.returncode, archive.args)
    leg, band = {'wavelengths': 3, 'spectral_mode': 'legacy'}, {'wavelengths': 3, 'spectral_mode': 'band'}
    tasks = dict(
        head=(tree, out / 'w_head', 'leg', leg),
        cur=(CUR, out / 'w_cur', 'leg', leg),
        band=(CUR, out / 'w_band', 'band', band),
        E=(CUR, out / 'w_E', 'bandE', band, 'E'),
        sigma=(CUR, out / 'w_sig', 'bandS', band, 'sigma'),
        shared_leg=(CUR, out / 'w_shared', 'leg', leg),
        sband=(CUR, out / 'w_sband', 'band', band, 'none', ON),
        sshared_leg=(CUR, out / 'w_sshared', 'leg', leg, 'none', ON),
    )
    with ThreadPoolExecutor(jobs) as ex:
        futures = {k: ex.submit(run, *v, legacy_runner=legacy_runner) for k, v in tasks.items()}
        R = {k: f.result() for k, f in futures.items()}
    R['shared_band'] = run(CUR, out / 'w_shared', 'band', band)  # after the legacy state on the same work root
    # More than one FW=15 chunk (16 band wavelengths, 450-800 nm: the reduced grid converges there): a direct run with
    # -4.5 deg in its rows vs M3 rows from the stored chunked source (run_extra)
    e16 = np.linspace(450, 800, 17)
    w16 = ((e16[:-1] + e16[1:]) / 2).tolist()
    b16 = dict(wavelengths=16, wavelengths_nm=w16, bin_edges_nm=e16.tolist(), spectral_mode='band')
    with ThreadPoolExecutor(2) as ex:
        f1 = ex.submit(run, CUR, out / 'w_16', 'src16', b16)
        f2 = ex.submit(run, CUR, out / 'w_16d', 'dir16', dict(b16, solar_elevation_deg=[-3.0, -4.5, -6.0]))
        R['src16'], R['dir16'] = f1.result(), f2.result()
    last = dict(wavelengths=1, wavelengths_nm=w16[-1:], bin_edges_nm=e16[-2:].tolist(), spectral_mode='band')
    R['last16'] = run(CUR, out / 'w_last16', 'last16', last)
    check('n=16 last wavelength == standalone band bin (within tol)', (within_tol(R['src16'][..., -1:], R['last16'])))
    R['x16'] = run(CUR, out / 'w_16', 'x16', b16, 'none', ('--source-out-name', 'src16', '--extra-elevations=-4.5'))
    R['sshared_band'] = run(CUR, out / 'w_sshared', 'band', band, 'none', ON)
    hits = [l for l in (out / 'w_sshared.band.log').read_text().splitlines() if '"attach_cache"' in l]
    check('§6-3 legacy table within tol of archived reference', (within_tol(R['head'], R['cur'])))
    check('band differs from legacy (the mode is live)', R['band'].tobytes() != R['cur'].tobytes())
    r = R['E'][..., 1] / np.where(R['band'][..., 1] != 0, R['band'][..., 1], 1)
    check(
        '§4-1 E post-multiply: bin 1 x2, bins 0/2 within tol',
        within_tol(R['E'][..., [0, 2]], R['band'][..., [0, 2]])
        and np.allclose(r[R['band'][..., 1] != 0], 2, rtol=1e-6, atol=0),
        f'ratio {r.min():.7f}..{r.max():.7f}',
    )
    check(
        '§4-2 wavelength independence: sigma of bin 1 only moves bin 1',
        within_tol(R['sigma'][..., [0, 2]], R['band'][..., [0, 2]])
        and not np.array_equal(R['sigma'][..., 1], R['band'][..., 1]),
        'max |d| others %.3g' % np.max(abs(R['sigma'][..., [0, 2]] - R['band'][..., [0, 2]])),
    )
    check('§4-6 cache: band after legacy on one work root == fresh band', (within_tol(R['shared_band'], R['band'])))
    check(
        'n>15 wavelengths: M3 row from the 2-chunk stored source == direct run row (within tol)',
        R['src16'].shape[-1] == 16
        and within_tol(
            R['x16'][list(np.round(xs, 3)).index(-4.5)] if (xs := load_hs(out / 'w_16', 'x16')) is not None else None,
            R['dir16'][1],
        ),
        f"shapes {R['src16'].shape} {R['x16'].shape} {R['dir16'].shape}",
    )
    check(
        '§4-6 cache with the stratospheric layer (attach cache hit) == fresh',
        (within_tol(R['sshared_band'], R['sband'])) and any('"result": "hit"' in l for l in hits),
        hits[0][hits[0].find('"result"') :][:40] if hits else 'no attach_cache phase',
    )


def test_units():
    """Run the existing CLI unit checks under pytest as well."""
    FAILS.clear()
    units()
    assert not FAILS, ', '.join(FAILS)


def test_check_meta_record():
    """spectral.check_meta_record: only a *signed* table (meta has `signature`) must name a known format; every table's physics
    must be known, and a table without physics (written before B2) reads as the legacy identity."""
    import pytest  # not at module level: this file is also a CLI harness (`python -m sosfuse2.tests.test_spectral`)
    from sosfuse2.atmosphere.components import physics, optics_state

    for record in ('v3', 'v4'):
        assert SP.check_meta_record(dict(signature='s', record_format=record)) == record
        assert (
            SP.check_meta_record(
                dict(signature='s', record_format=record, physics=physics(), optics_state=optics_state({}))
            )
            == record
        )
    for bad in (None, 'v2', 'merge49 record text'):
        with pytest.raises(ValueError, match='E_PROVENANCE_FORMAT'):
            SP.check_meta_record(dict(signature='s', record_format=bad))
    with pytest.raises(ValueError, match='E_PROVENANCE_FORMAT'):
        SP.check_meta_record(dict(signature='s'))  # signed, `record_format` key absent
    assert (
        SP.check_meta_record(dict(record_format='derived table: merge of two signed tables'))
        == 'derived table: merge of two signed tables'
    )
    assert SP.check_meta_record(dict(id='x')) is None  # unsigned and without a `record_format` field
    assert SP.table_block(dict(record_format='free text', settings=dict(spectral=None))) is None
    for meta in (
        dict(record_format='free text', physics='lambda4_v0'),
        dict(signature='s', record_format='v4', physics=dict(physics(), minor_absorbers='on')),
    ):
        with pytest.raises(ValueError, match='E_PHYSICS_UNKNOWN'):
            SP.check_meta_record(meta)


def test_block_key_compares_the_edges_with_their_digest():
    """Blocks are compared by the digest of their bin edges, so edges changed without it would pass as equal."""
    import pytest

    block = SP.block(dict(spectral_mode='band', bin_edges_nm=[500.0, 540.0, 580.0]), np.array([520.0, 560.0]), True)
    stored = json.loads(json.dumps(block))
    assert SP.block_key(stored) == SP.block_key(block)
    changed = dict(stored, bin_edges_nm=[500.0, 550.0, 580.0])
    missing = {k: v for k, v in stored.items() if k != 'bin_edges_nm'}
    nested = dict(stored, bin_edges_nm=[stored['bin_edges_nm']])
    for bad in (changed, missing, nested, {k: v for k, v in stored.items() if k != 'bin_edges_sha256'}):
        for use in (
            lambda: SP.check_same_spectral(block, bad),
            lambda: SP.table_block(dict(record_format='v6', signature='s', settings=dict(spectral=bad))),
            lambda: SP.table_weights(bad, [520.0, 560.0]),
        ):
            with pytest.raises(ValueError, match='^E_SPECTRAL_EDGES: bin_edges_nm missing or different'):
                use()
    for wavelengths in ([520.0], [520.0, 560.0, 570.0]):
        with pytest.raises(ValueError, match='^E_SPECTRAL_MISMATCH: . wavelengths for 2 spectral bins'):
            SP.table_weights(block, wavelengths)


def test_ozone_temperature_may_be_written_as_a_float():
    edges, wl = [500.0, 540.0, 580.0], np.array([520.0, 560.0])
    for kelvin in (213, 233, 253):
        whole, real = (
            SP.block(dict(spectral_mode='band', bin_edges_nm=edges, ozone_temperature_K=t), wl, True)
            for t in (kelvin, float(kelvin))
        )
        assert whole == real and real['ozone_column'] == f'ozone_{kelvin}K'



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', action='store_true')
    p.add_argument('--out', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    a = p.parse_args()
    units()
    if a.runs:
        runs(a.out or Path(tempfile.mkdtemp(prefix='test_spectral_')), a.jobs)
    print('FAILED: ' + ', '.join(FAILS) if FAILS else 'ALL PASS')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
