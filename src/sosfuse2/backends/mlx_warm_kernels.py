"""MLX transport kernel signatures. The input order matches mlx_runtime._launch.

MLX adds the Metal signature and template constants to each function body.
Each name below also names its file in backends/metal/.
"""

from ..foundation.paths import metal_source

HEADER = metal_source('header')

# Input names, output names. Use a single space as the separator.
SIGNATURES = {
    'panels': ('rays ro intervals quad hg cg tab phys aer seg_ext', 'points c0cp segment_sum owners st_acc'),
    'seg_prefix': ('ro segment_sum ext_min', 'seg_depth'),
    'basis': ('compact norms co frames ends bd_flag', 'basis cosine expanded'),
    'vp_count': ('c0cp live_map seg_depth meta', 'counts'),
    'vp_scatter': ('c0cp owners live_map seg_depth offs meta', 'sorted_rcp inv_slot'),
    'vp_blocks': ('offs inc live_ir', 'bstart blk'),
    'vp_vprod': ('bstart blk sorted_rcp basis src_sh densities', 'aero'),
    'vp_vprod_f4_w64': ('bstart blk sorted_rcp compact src_sh densities', 'aero'),
    'integrate': (
        'rays offsets points c0cp segment_sum src_rayleigh aero inv_slot densities live_map extinction phys '
        'boundary end_index frame cell_off angles raw_sh intervals quad polar basis_table st_acc seg_ext coarse prior_flags',
        'weighted flags',
    ),
    'first': (
        'compact frames co ro intervals shadow quad sun_h sun_col tab phys aer extinction asca boundary ends '
        'end_index hg cg gm cell_gflag g_idx g_f0 g_f1 st_phase seg_ext',
        'weighted',
    ),
    'project': ('cells basis cosine weighted compact proj_mode', 'moment'),
    'hg_table': ('owners goff gdir gval phys', 'table'),
    'strato_lut': ('chi', 'lut'),
    'mie_table': ('owners goff gdir gval st_lut', 'table'),
}

KERNELS = {name: (*signature, metal_source(name)) for name, signature in SIGNATURES.items()}
