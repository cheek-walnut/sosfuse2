#include "cuda_block.h"
#include "projections.cu"

int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    // Binary stdin and stdout follow the array order in test_projection_batches.py.
    const int cells = std::atoi(argv[1]);
    const auto offsets = read_vector<int64_t>(cells + 1);
    const int64_t lo = offsets[0], nr = offsets.back();
    const auto targets = read_vector<float>(9 * cells);
    const auto dirs = read_vector<float>(3 * nr);
    const auto weights = read_vector<float>(nr);
    const auto aa = read_vector<float>(K), bb = read_vector<float>(K), dd = read_vector<float>(33);
    const auto rad = read_vector<float>(4 * TW * (nr - lo));
    const auto basis = read_vector<float>(K * (nr - lo));
    if (std::getchar() != EOF)
        return 2;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<float> moments(cells * NMOM * TW, NAN), flux(cells * TW, NAN);
        int columns = cells, rows = 1, threads = FLP_THREADS;
        if (pass == 1)
            columns *= (K + 127) / 128 + 1;
        if (pass == 2) {
            rows = (NMOM + 1 + SP_MOMENTS - 1) / SP_MOMENTS;
            threads = SP_THREADS;
        }
        blocks(threads, columns, rows, [&] {
            if (pass == 0)
                fl_project(cells, lo, offsets.data(), targets.data(), dirs.data(), weights.data(), aa.data(),
                           bb.data(), dd.data(), rad.data(), .2f, moments.data(), flux.data());
            if (pass == 1)
                sh_project(cells, lo, offsets.data(), targets.data(), dirs.data(), weights.data(), aa.data(),
                           bb.data(), dd.data(), rad.data(), .2f, moments.data(), flux.data());
            if (pass == 2)
                sos_slim_proj(cells, 4, lo, offsets.data(), targets.data(), dirs.data(), weights.data(), nullptr,
                              basis.data(), rad.data(), .2f, moments.data(), flux.data());
        });
        std::fwrite(moments.data(), sizeof(float), moments.size(), stdout);
        std::fwrite(flux.data(), sizeof(float), flux.size(), stdout);
    }
}
