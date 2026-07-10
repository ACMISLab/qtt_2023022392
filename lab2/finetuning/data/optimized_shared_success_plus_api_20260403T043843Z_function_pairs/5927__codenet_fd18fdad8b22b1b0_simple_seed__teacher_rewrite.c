/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5927
 * Dataset record id: teacher::codenet_fd18fdad8b22b1b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_fd18fdad8b22b1b0_simple_seed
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
void sieve_mark(int *prime, int max) {
    if (max > 0) prime[0] = 0;
    if (max > 1) prime[1] = 0;
    for (int i = 4; i < max; i += 2) {
        prime[i] = 0;
    }
    for (int i = 2; i < max; ++i) {
        if (prime[i]) {
            for (int j = 3 * i; j < max; j += 2 * i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *prime, int max)
{
    if (max <= 0) {
        return;
    }

    int32_t *p = (int32_t *)prime;
    p[0] = 0;
    if (max > 1) {
        p[1] = 0;
    }

    if (max > 4) {
        const ptrdiff_t stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int32_t);
        int idx = 4;
        while (idx < max) {
            int remaining = ((max - 1 - idx) >> 1) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p + idx, stride_bytes, vz, vl);
            idx += (int)(vl << 1);
        }
    }

    for (int i = 2; i < max; ++i) {
        if (p[i]) {
            int step = i + i;
            int j = i * 3;
            if (j >= max) {
                continue;
            }

            const ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
            while (j < max) {
                int remaining = (max - 1 - j) / step + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + j, stride_bytes, vz, vl);
                j += (int)(vl * (size_t)step);
            }
        }
    }
}
