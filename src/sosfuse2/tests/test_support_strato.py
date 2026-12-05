"""Kernel flag lists shared by the host-only stratosphere tests."""

C = (
    'GROUND_PHASE_BATCH',
    'LANE_ATTEN',
    'LANE_GROUND',
    'LM_LUT',
    'PHASE1_TRACE3',
    'PHASE2_NOBARRIER',
    'POINT_NOINLINE',
    'RAY_CONST_SHARED',
    'SH_AUX',
    'SPECIALIZE',
)
C2 = C + ('TRANSPORT_WAVE_LANES', 'SH_AUX_PAIR')
BYTE = ('STRATO_LANE_GROUND', 'STRATO_LANE_FIRSTVAL')
NEW = BYTE + ('STRATO_SH_AUX', 'STRATO_MIE_LUT', 'STRATO_MIE_LUT_FINE')
