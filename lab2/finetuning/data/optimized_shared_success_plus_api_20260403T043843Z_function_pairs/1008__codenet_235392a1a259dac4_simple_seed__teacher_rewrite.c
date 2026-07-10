/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1008
 * Dataset record id: teacher::codenet_235392a1a259dac4_simple_seed::grounded_direct_v1
 * sample_id: codenet_235392a1a259dac4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int build_tetra_dp(long long n_max, long long *restrict tetra, long long *restrict alldp) {
    long long i = 1;
    int tetra_count = 0;
    long long t = i * (i + 1) * (i + 2) / 6;

    while (t < n_max) {
        tetra[tetra_count] = t;
        ++tetra_count;
        ++i;
        t = i * (i + 1) * (i + 2) / 6;
    }

    for (long long j = 0; j < n_max; ++j) {
        alldp[j] = 1000000000000000000LL;
    }
    if (n_max > 0) {
        alldp[0] = 0;
    }

    return tetra_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_tetra_dp(long long n_max, long long *restrict tetra, long long *restrict alldp)
{
    long long i = 1;
    int tetra_count = 0;
    long long t = i * (i + 1) * (i + 2) / 6;

    while (t < n_max) {
        tetra[tetra_count] = t;
        ++tetra_count;
        ++i;
        t = i * (i + 1) * (i + 2) / 6;
    }

    if (n_max > 0) {
        const int64_t fill = 1000000000000000000LL;
        long long *dst = alldp;
        size_t remaining = (size_t)n_max;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e64m8(remaining);
            vint64m8_t vfill = __riscv_vmv_v_x_i64m8(fill, vl);
            __riscv_vse64_v_i64m8((int64_t *)dst, vfill, vl);
            dst += (long long)vl;
            remaining -= vl;
        }
        alldp[0] = 0;
    }

    return tetra_count;
}
