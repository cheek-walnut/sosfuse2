#include "cuda_scalar.h"
#include "kernel.cu"

extern "C" void contract(const float *y, const float *coeff, int live_a, int live_s, float *out,
                         float *strato_out, float *last, float *strato_last, int *tags_out) {
    Sample s{};
    for (int c = 0; c < 4; c++) {
        s.cell[c] = 10 + c;
        for (int w = 0; w < TW; w++) {
            s.c32[c][w] = -17.f;
#ifdef STRATO
            s.st_c32[c][w] = -19.f;
#endif
        }
    }
    for (int lane = 0; lane < 32; lane++) {
        float a[4][TW], b[4][TW];
        int tags[4] = {-1, -1, -1, -1};
        for (int c = 0; c < 4; c++)
            for (int w = 0; w < TW; w++) {
                a[c][w] = -11.f;
                b[c][w] = -13.f;
            }
        contract_corner(s, a, b, tags, y, coeff, lane, 0, 1, 3, live_a, live_s);
        reuse_corner<1, 0>(s, a, b, tags, lane);
        for (int c = 0; c < 4; c++)
            for (int w = 0; w < TW; w++) {
                out[(lane * 4 + c) * TW + w] = a[c][w];
                strato_out[(lane * 4 + c) * TW + w] = b[c][w];
            }
        for (int c = 0; c < 4; c++)
            tags_out[lane * 4 + c] = tags[c];
    }
    for (int c = 0; c < 4; c++)
        for (int w = 0; w < TW; w++) {
            last[c * TW + w] = s.c32[c][w];
#ifdef STRATO
            strato_last[c * TW + w] = s.st_c32[c][w];
#else
            strato_last[c * TW + w] = -19.f;
#endif
        }
}
extern "C" void views(const float *tensor, const float *weights, const int *cells, const float *moment,
                      float *out) {
    Sample s{};
    PointM2 compact{};
    for (int k = 0; k < 16; k++)
        s.T[k] = compact.T[k] = tensor[k];
    for (int c = 0; c < 4; c++) {
        s.sw[c] = compact.sw[c] = weights[c];
        s.cell[c] = compact.cell[c] = cells[c];
    }
    s.ir = compact.ir = 7;
    s.h = compact.h = 83.25f;
    FullSampleView<Sample> full(s);
    CompactSampleView small(compact);
    for (int c = 0; c < 4; c++) {
        out[c] = full.rotate(c, moment);
        out[4 + c] = small.rotate(c, moment);
        out[8 + c] = full.weight(c);
        out[12 + c] = small.weight(c);
        out[16 + c] = full.cell(c);
        out[20 + c] = small.cell(c);
    }
    out[24] = full.ir();
    out[25] = small.ir();
    out[26] = full.height();
    out[27] = small.height();
}
