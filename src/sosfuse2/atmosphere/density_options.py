"""Density selections shared by saved states, the planner, queue and single-state CLI.

Keep this import free of numerical dependencies. The queue builds its
parser before workers choose the environment for their BLAS libraries.
"""

LEGACY = dict(density_profile='exp8', ozone_profile='triangle', rayleigh_column='keep')
DEFAULTS = dict(density_profile='usstd76', ozone_profile='usstd76', rayleigh_column='usstd')
CHOICES = dict(
    density_profile=('exp8', 'usstd76'), ozone_profile=('triangle', 'usstd76'), rayleigh_column=('keep', 'usstd')
)
# profile_inputs validates these numeric fields after the string selections.
EXTRA = ('profile_step_km', 'external_profile')


def options(state):
    raw = state.get('density', {})
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS) - set(EXTRA):
        raise ValueError('E_DENSITY_OPTIONS')
    missing = [k for k in DEFAULTS if k not in raw]
    if 'density' in state and missing:
        raise ValueError(
            'E_DENSITY_PARTIAL: missing '
            + ', '.join(missing)
            + '; specify density_profile/ozone_profile/rayleigh_column together: '
            'exp8/triangle/keep (through 1.4.0) or usstd76/usstd76/usstd (default)'
        )
    opt = dict(DEFAULTS, **{k: v for k, v in raw.items() if k in DEFAULTS})
    if any(opt[k] not in CHOICES[k] for k in opt):
        raise ValueError('E_DENSITY_OPTIONS')
    return opt


def check_extended_air(state):
    """An extended top continues the US76 profile above 80 km, so the state must name that air and no external table."""
    raw = state.get('density', {})
    if not isinstance(raw, dict) or raw.get('density_profile') != 'usstd76' or 'external_profile' in raw:
        raise ValueError('E_SETTINGS_TOP: extended top requires an explicit usstd76 air profile without external PROFILE')


def add_arguments(parser, *, help_text=None):
    if help_text is None:
        help_text = (
            'overrides the state density block. The block and these options together must give all three '
            '(if neither is given, use usstd76/usstd76/usstd)'
        )
    for key in DEFAULTS:
        parser.add_argument('--' + key.replace('_', '-'), choices=CHOICES[key], default=None, help=help_text)
