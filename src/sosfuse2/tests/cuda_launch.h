// Forward Python's positional launches. Deduce parameter types and order
// from the entry point itself, including which arguments are passed by value.
#ifndef SOSFUSE2_TEST_CUDA_LAUNCH_H
#define SOSFUSE2_TEST_CUDA_LAUNCH_H

#include <type_traits>
#include <utility>
#include "cuda_block.h"

template <class T> static T argument(void *address) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<T>(address);
    } else {
        T scalar;
        std::memcpy(&scalar, address, sizeof(scalar));
        return scalar;
    }
}

struct Launch {
    int threads, columns, rows, count;
    void **args;
    void (*prepare)() = nullptr;
    bool (*intact)() = nullptr;

    template <class... Args, size_t... I> int run(void (*entry)(Args...), std::index_sequence<I...>) const {
        if (count != sizeof...(Args))
            return 1;
        int status = 0;
        blocks(threads, columns, rows, [&] {
            if (prepare) {
                if (threadIdx.x == 0)
                    prepare();
                __syncthreads();
            }
            entry(argument<Args>(args[I])...);
            if (intact) {
                __syncthreads();
                if (threadIdx.x == 0 && !intact())
                    status = 2;
            }
        });
        return status;
    }

    template <class... Args> int operator()(void (*entry)(Args...)) const {
        return run(entry, std::index_sequence_for<Args...>{});
    }
};

#endif // SOSFUSE2_TEST_CUDA_LAUNCH_H
