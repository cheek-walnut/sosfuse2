#include "cuda_scalar.h"
#include "kernel.cu"

static_assert(ColumnRecord::width == TEST_COLUMN_WIDTH);
static_assert(sizeof(ColumnRecord) == TEST_COLUMN_STRIDE);
static_assert(ColumnRecord::header_words * sizeof(float) == TEST_HEADER_BYTES);
static_assert(ColumnRecord::strato_slot == TEST_STRATO_SLOT);

extern "C" void columns(float *buffer, float *direct, float *preloaded) {
    Transport<Sample> transport{};
    transport.nq = 3;
    transport.column_rows = ColumnRecord::rows(buffer);
    ColumnRecord &row = transport.column_record(8, 7, 1);
    for (int w = 0; w < FW; ++w)
        row.write_basis(w, w + 0.5f);
    ColumnRecord cached{};
    cached.preload_from(row);
    for (int k = 0; k < NCOMP; ++k) {
        direct[k] = row.component(k);
        preloaded[k] = cached.component(k);
    }
    direct[NCOMP] = row.stratosphere();
    preloaded[NCOMP] = cached.stratosphere();
}
