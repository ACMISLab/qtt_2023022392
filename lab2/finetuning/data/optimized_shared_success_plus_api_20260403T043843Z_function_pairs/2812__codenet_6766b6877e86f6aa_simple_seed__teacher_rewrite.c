/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2812
 * Dataset record id: teacher::codenet_6766b6877e86f6aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_6766b6877e86f6aa_simple_seed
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
void simple_seed(int K, int *restrict p) {
    for (int i = 0; i < K; ++i) {
        p[i] = 1;
    }
    if (K > 0) p[0] = 0;
    if (K > 1) p[1] = 0;

    for (int i = 2; i * i <= K; ++i) {
        if (p[i]) {
            for (int j = 2; i * j < K; ++j) {
                p[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int K, int *restrict p)
{
    int i = 0;
    while (i < K) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(K - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, vone, vl);
        i += (int)vl;
    }

    if (K > 0) p[0] = 0;
    if (K > 1) p[1] = 0;

    for (int prime = 2; (long long)prime * (long long)prime < (long long)K; ++prime) {
        if (p[prime]) {
            int j = prime * prime;
            ptrdiff_t stride = (ptrdiff_t)prime * (ptrdiff_t)sizeof(int32_t);
            while (j < K) {
                size_t remaining = (size_t)(K - j);
                size_t cnt = (remaining + (size_t)prime - 1) / (size_t)prime;
                size_t vl = __riscv_vsetvl_e32m1(cnt);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)p + j, stride, vzero, vl);
                j += (int)vl * prime;
            }
        }
    }
}
