"""The text shown for a finished queue plan: groups, items, order, commands and the cold work."""


def summary(plan):
    rows = {r['id']: r for r in plan['states']}
    items = plan['items']
    lines = []
    inp = plan['inputs']
    geo = plan['geometry']
    lines.append(
        f"QUEUE PLAN  {inp['states']}  states={len(rows)}  gpus={len(plan['gpus'])}  workers/gpu={plan['workers_per_gpu']}"
        f"  column workers={plan['resources']['column_workers']}"
        f"  cost profile={plan['cost_profile']['name']}  host={plan['host']['machine']}"
    )
    for g in geo:
        lines.append(
            f"geometry endpoints_{g['signature']}: "
            + (
                f"complete (main {g['rays']['main']:,} rays, ground {g['rays']['ground']:,})"
                if g['complete']
                else 'NOT built (cold geometry; column keys unknown)'
            )
        )

    def fmt(value):
        return 'unmeasured' if value is None else f'{value:.1f} s'

    lines.append('COLUMN GROUPS (stratosphere columns, column_cache)')
    for grp in plan['groups']['column']:
        lines.append(
            f"  {grp['label']:<26} states={len(grp['states']):<3} "
            + '  '.join(
                f"{items[i]['bundle']} {str(items[i]['key'])[:16]} {'hit' if items[i]['hit'] else 'MISS'} {fmt(items[i]['cost_seconds'])}"
                for i in grp['items']
            )
            + f"  rep={grp['representative']}"
        )
    lines.append('ATTACH GROUPS (lock = attach_lock_name, file = _geometry_key; platform-dependent)')
    for grp in plan['groups']['attach']:
        lines.append(
            f"  {grp['lock']}  key {grp['key'][:16]}  {'hit' if grp['hit'] else 'MISS'}  lock_done={grp['lock_done']}"
            f"  states={len(grp['states'])}  rep={grp['representative']}"
        )
    other = [(i, it) for i, it in items.items() if it['kind'] not in ('column', 'attach')]
    if other:
        lines.append('HOST / AEROSOL / GEOMETRY ITEMS')
        for i, it in other:
            lines.append(
                f"  {it['kind']:<16} {str(it['key'])[:24]:<24} {'hit' if it['hit'] else 'MISS'}  {fmt(it['cost_seconds'])}"
                f"  states={len(it['states'])}  rep={it.get('owner')}"
            )
    for g in plan['gpus']:
        if not g['ids']:
            continue
        lines.append(
            f"GPU {g['gpu']} order (est {g['est_seconds']:.0f} s; first wave = first {plan['workers_per_gpu']}):"
        )
        for k, i in enumerate(g['ids']):
            row = rows[i]
            tag = row['role']
            if tag == 'representative':
                tag += f" cold {row['cold_seconds']:.1f} s wall ({row['cold_cpu_seconds']:.1f} s serial)"
            if row['waits_for']:
                tag += f" after {','.join(row['waits_for'])}"
            lines.append(f"  {k + 1:>3}. {i:<36} {tag}")
        for w in g['expected_waits']:
            lines.append(
                f"  ! {w['id']} starts in the first wave and waits on {','.join(w['waits_for'])} (no warm state to run instead)"
            )
        lines.append('  ' + g['command'])
    cold = plan['cold_cpu_seconds']
    lines.append(
        f"cold CPU (missing items once each, serial, profile {plan['cost_profile']['name']}): {cold['total_known']:.1f} s known"
        + (f" + {len(cold['unmeasured_items'])} unmeasured item(s)" if cold['unmeasured_items'] else '')
        + '  by kind: '
        + ', '.join(f'{k} {v:.1f} s' for k, v in cold['by_kind'].items())
        + f"\n  with {plan['resources']['column_workers']} column worker(s) (speed-up {plan['resources']['column_speedup']:.2f}"
        f" on column/endpoint02): {cold['wall_known_with_column_workers']:.1f} s wall if one state did all of it"
        f"\n  workers: {plan['resources']['workers_basis']}\n  column workers: {plan['resources']['column_workers_basis']}"
    )
    return '\n'.join(lines) + '\n'
