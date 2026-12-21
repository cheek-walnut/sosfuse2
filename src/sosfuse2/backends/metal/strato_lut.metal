// Build 1D Mie phase LUT [STRATO_LUT_BINS + 1, W] on device from strato_chi [33, W].

uint idx = thread_position_in_grid.x;
int total = (STRATO_LUT_BINS + 1) * W;
if (int(idx) >= total)
    return;
int i = int(idx) / W;
int w = int(idx) % W;
float u = -1.f + float(i) * (2.f / float(STRATO_LUT_BINS));
lut[idx] = strato_mie_phase(u, w, chi, W);
