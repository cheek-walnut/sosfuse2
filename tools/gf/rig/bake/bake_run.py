"""Pipeline arguments for the 1.14.1 checker to compare against the fixed 1.10.6 table."""


def common(paths):
    cache = paths.work / 'cache'
    return [
        '--states', str(paths.plan / 'states.json'),
        '--work-root', str(paths.work),
        '--geometry-cache', str(cache / 'geometry'),
        '--column-cache', str(cache / 'columns'),
        '--keep-geometry', '--geometry-layers', '2',
        '--settings-json', str(paths.plan / 'settings.json'),
        '--backend', 'cupy',
    ]
