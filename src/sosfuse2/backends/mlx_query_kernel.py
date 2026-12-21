"""Metal transport of the four per-ray observer tensor components.

Each multiple-scattering node records a 4x4 rotation (0:16), four spatial
weights (16:20), the base cell bits (20), two Rayleigh and two aerosol
densities (21:25), two mixing coefficients (25:27), the azimuth cosine
series (27:28+L), then the attenuated path weights for all wavelengths.
"""

from ..foundation.paths import metal_source

HELPERS = metal_source('query_helpers')

# See mlx_query._Observer for windowing and the order of the input buffers.
SIGNATURES = {
    'prepare': (
        'rays offsets segments quad hg cg tab phys layer dens ext sun_h sun_col asca window prior '
        'gm g_idx g_f0 g_f1 st_phase',
        'out factors',
    ),
    'modes': ('basis field pairs st_comb', 'out'),
    'multiple': ('rays offsets factors modes slots field window prior smodes st_comb', 'out'),
}

KERNELS = {name: (*signature, metal_source(f'query_{name}')) for name, signature in SIGNATURES.items()}
