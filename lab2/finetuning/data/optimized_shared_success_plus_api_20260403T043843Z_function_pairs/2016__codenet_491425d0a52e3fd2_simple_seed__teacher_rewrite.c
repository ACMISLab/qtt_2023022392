/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2016
 * Dataset record id: teacher::codenet_491425d0a52e3fd2_simple_seed::grounded_direct_v1
 * sample_id: codenet_491425d0a52e3fd2_simple_seed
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
void hurui(int max, int *prime) {
    for (int i = 0; i <= max; ++i) prime[i] = 1;
    if (max >= 0) prime[0] = 0;
    if (max >= 1) prime[1] = 0;
    for (int i = 2; i * i <= max; ++i) {
        if (prime[i]) {
            for (int j = 2; i * j <= max; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void hurui(int max, int *prime)
{
    if (max >= 0) {
        int32_t *p = (int32_t *)prime;
        int i = 0;
        while (i <= max) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((max - i) + 1));
            vint32m1_t v = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p + i, v, vl);
            i += (int)vl;
        }
        p[0] = 0;
        if (max >= 1) p[1] = 0;
    }

    for (int i = 2; (long long)i * (long long)i <= (long long)max; ++i) {
        if (prime[i]) {
            int k = i * i;
            int count = (max - k) / i + 1;
            int32_t *base = (int32_t *)prime + k;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, stride_bytes, v0, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)i;
                count -= (int)vl;
            }
        }
    }
}
