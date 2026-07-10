/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6187
 * Dataset record id: teacher::codenet_a8c6ab7322dac39e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a8c6ab7322dac39e_simple_seed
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
void seive(int n, int *prime, int *isPrime) {
    for (int i = 0; i < n; ++i) {
        prime[i] = i;
        isPrime[i + 1] = 1;
    }
    isPrime[0] = 0;
    if (n >= 1) {
        isPrime[1] = 0;
    }
    for (int i = 2; i < n; ++i) {
        if (isPrime[i]) {
            for (int j = i + i; j <= n; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seive(int n, int *prime, int *isPrime)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vuint32m1_t v =
            __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prime + i), v, vl);
        __riscv_vse32_v_i32m1((int32_t *)(isPrime + i + 1),
                              __riscv_vmv_v_x_i32m1(1, vl), vl);
        i += (int)vl;
    }

    isPrime[0] = 0;
    if (n >= 1) {
        isPrime[1] = 0;
    }

    for (int p = 2; p < n; ++p) {
        if (isPrime[p]) {
            int j = p + p;
            const long stride = (long)p * (long)sizeof(int);
            while (j <= n) {
                int remaining = (n - j) / p + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                __riscv_vsse32_v_i32m1((int32_t *)(isPrime + j), stride,
                                       __riscv_vmv_v_x_i32m1(0, vl), vl);
                j += (int)vl * p;
            }
        }
    }
}
