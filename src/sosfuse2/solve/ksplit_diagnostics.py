"""Optional split transport dumps and comparisons against reference passes."""

import json

import numpy as np

from ..atmosphere.components import column_record_chunk
from ..backends.flags import MOMENTS
from ..backends.vram_budget import aero_w
from .ksplit_budget import VPROD_VERIFY_STAGE
from .ksplit_tolerance import compare_chunks, compare_tol, log_summary


class SplitDiagnostics:
    """Read the executor's live buffers while each verification window is valid."""

    def wf_dump(self, path, tag, kb, args, W, boundary, span, ray_rads, slim_s, where):
        """Save one chunk's KSPLIT=3 slimray inputs and its ray radiances (ray_rads[(ray-r0)*4W + 4w+k]) so the
        streaming kernel can be run on real inputs and compared. Opt-in by SOSFUSE2_WF_DUMP=<dir>; production behaviour unchanged."""
        import pathlib

        xp = self.context.xp
        H = self.context.host
        c0, c1, r0, nray = span.start, span.stop, span.ray, span.rays
        base, npt = span.point, span.points
        d = pathlib.Path(path)
        d.mkdir(parents=True, exist_ok=True)
        xp.cuda.Device().synchronize()  # the slimray launches above are asynchronous on their stream
        # Keep the historical dump names independent of parameter positions in sos_fused.
        aliases = dict(first_arg='first', phase_arg='phase', boundary_arg='boundary_flag', aerosol_g='g')
        names = (
            'cells',
            'nh',
            'nc',
            'nq',
            'nsh',
            'nsx',
            'first_arg',
            'phase_arg',
            'boundary_arg',
            'cell_off',
            'starts',
            'targets',
            'dirs',
            'edge_off',
            'edges',
            'lower',
            'end_j',
            'end_f',
            'end_col',
            'hits',
            'gu',
            'h',
            'chi',
            'hr',
            'ha',
            'ext',
            'height',
            'aerosol_g',
            'mix',
            'albedo',
            'boundary',
            'st_ext',
            'st_sca',
            'st_chi',
            'st_density',
            'st_end_col',
        )
        out = {}
        for name in names:
            value = args[name]
            out[aliases.get(name, name)] = np.asarray(H(value) if hasattr(value, 'shape') else value)
        out['src_rows4'] = np.asarray(H(args['src'][:, :4, :]))  # only these source rows enter SLIM
        AW = aero_w(W)
        out['aero'] = np.asarray(
            H(self.ksplit_aero[: npt * 4 * AW])
        )  # chunk-local [point][corner][AW], slot = point-base
        out['records'] = np.asarray(H(column_record_chunk(kb['buf'], base, npt)))
        out['hdr64'] = np.asarray(H(kb['hdr64']))
        out['pcum'] = np.asarray(kb['pcum'])
        out['co'] = np.asarray(kb['co'])
        out['ray_rads'] = np.asarray(H(ray_rads[: nray * 4 * W])).reshape(nray, 4 * W)
        out['meta'] = np.array(
            json.dumps(
                dict(
                    where,
                    c0=int(c0),
                    c1=int(c1),
                    r0=int(r0),
                    nray=int(nray),
                    base=int(base),
                    npt=int(npt),
                    W=int(W),
                    AW=int(AW),
                    boundary=bool(boundary),
                    slim_gpu_seconds=float(slim_s),
                    K=int(self.context.K),
                    L=int(self.context.L),
                    aero_rows_per_point=4,
                    column_record_version=2,
                )
            )
        )
        np.savez(d / f'{tag}.npz', **out)
        raw = self.context.raw_kernel(W, 0, MOMENTS, boundary, ray_limit=True, variant='slimray')
        (d / 'slimray_kernel.cu').write_text(raw.code)
        (d / 'slimray_options.json').write_text(json.dumps(list(raw.options)))
        print(
            'KSPLIT '
            + json.dumps(
                dict(
                    event='wf_dump',
                    path=str(d / f'{tag}.npz'),
                    nray=int(nray),
                    npt=int(npt),
                    src_absmax=float(np.abs(out['src_rows4']).max()),
                    rays_absmax=float(np.abs(out['ray_rads']).max()),
                )
            ),
            flush=True,
        )

    def verify_result(self, event, result, where):
        info = dict(where, **log_summary(result))
        print('KSPLIT ' + json.dumps(dict(event=event, ok=result['pass_'], **info)), flush=True)
        if not result['pass_']:
            raise RuntimeError('E_KSPLIT_VERIFY: ' + event + ': ' + json.dumps(info))

    def vprod_verify(self, lo, hi, W, where, valid_points, pc, aw=None):
        """Aero scale: all valid point/corner records of one target cell x wavelength. aw = record row stride (aero_w(W); the
        pad lanes >= W are dropped before comparing).
        Windows/chunks contain whole target cells; stage pieces cannot change S_g.
        c0cp metadata, not observed writes, defines the consumed slots.
        """
        r, alpha = self._verify_tolerances
        wa, wb = where['window']
        base = where['base']
        p0, p1 = int(pc[wa]) - base, int(pc[wb]) - base
        aw = aw or aero_w(W)
        start, end = p0 * 4 * aw, p1 * 4 * aw
        actual = np.ascontiguousarray(self._vprod_snap[start - lo : end - lo].reshape(-1, 4, aw)[:, :, :W])
        ref = np.ascontiguousarray(self.context.host(self.ksplit_aero[start:end]).reshape(-1, 4, aw)[:, :, :W])

        # Metadata is generated only for each arithmetic piece, never for all
        # point/corner/wavelength slots in the window.
        def valid(i, j):
            return valid_points[p0 + np.arange(i, j) // (4 * W)]

        def groups(i, j):
            slots = np.arange(i, j)
            cells = np.searchsorted(pc, int(pc[wa]) + slots // (4 * W), side='right') - 1
            return cells * W + slots % W

        result = compare_tol(actual, ref, valid, groups, r, alpha, details=False, stage_size=VPROD_VERIFY_STAGE)
        info = dict(where, cells=wb - wa)
        if result.get('peak') is not None:
            point, corner, wave = result['peak']
            info.update(max_cell=int(np.searchsorted(pc, int(pc[wa]) + point, side='right') - 1), max_wavelength=wave)
        if result['first'] is not None:
            point, corner, wave = result['first']
            info.update(
                cell=int(np.searchsorted(pc, int(pc[wa]) + point, side='right') - 1),
                point=int(pc[wa]) + point,
                corner=corner,
                wavelength=wave,
            )
        self.verify_result('verify_aero', result, info)

    def slim2_verify_rays(self, rays, dump, n, W, where):
        """Ray x wavelength groups include all four components, independent of launch chunks."""
        a = self.context.host(rays[:n]).reshape(-1, W, 4)
        b = self.context.host(dump[:n]).reshape(-1, W, 4)
        groups = (np.arange(a.shape[0])[:, None, None] + where['first_ray']) * W + np.arange(W)[None, :, None]
        result = compare_tol(a, b, True, groups, *self._verify_tolerances)
        if result['first'] is not None:
            ray, wave, comp = result['first']
            where = dict(where, ray=where['first_ray'] + ray, wavelength=wave, component=comp)
        self.verify_result('verify_rays', result, where)

    def slim2_verify_proj(self, chunks, where):
        """Moment x wavelength (and separately flux x wavelength), across ALL chunk cells.
        Retain host projection snapshots until all chunks finish so S_g is global.
        """
        for name, ai, bi in (('moments', 2, 4), ('flux', 3, 5)):
            pieces = []
            for chunk in chunks:
                a, b = chunk[ai], chunk[bi]
                groups = np.arange(np.prod(b.shape[1:])).reshape((1, *b.shape[1:]))
                pieces.append((a, b, True, groups))
            result = compare_chunks(pieces, *self._verify_tolerances, details=False, stage_size=VPROD_VERIFY_STAGE)
            info = dict(where, quantity=name)
            if result['first'] is not None:
                index = result['first'][0]
                for chunk in chunks:
                    b = chunk[bi]
                    if index < b.size:
                        pos = np.unravel_index(index, b.shape)
                        info.update(
                            chunk_cells=[chunk[0], chunk[1]],
                            cell=chunk[0] + int(pos[0]),
                            slot=[int(x) for x in pos[1:]],
                        )
                        break
                    index -= b.size
            self.verify_result('verify_proj', result, info)
