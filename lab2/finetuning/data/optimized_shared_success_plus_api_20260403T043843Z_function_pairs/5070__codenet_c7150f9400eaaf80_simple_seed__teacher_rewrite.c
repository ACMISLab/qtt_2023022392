/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5070
 * Dataset record id: teacher::codenet_c7150f9400eaaf80_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7150f9400eaaf80_simple_seed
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
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= max; ++i) {
        if (prime[i]) {
            for (int j = i * i; j <= max; j += i) {
                prime[j] = 0;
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
        size_t n = (size_t)max + 1u;
        size_t idx = 0;
        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - idx);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p + idx, v1, vl);
            idx += vl;
        }
    }

    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i * i <= max; ++i) {
        if (prime[i]) {
            int j = i * i;
            size_t remaining = ((size_t)(max - j) / (size_t)i) + 1u;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            int32_t *base = (int32_t *)(prime + j);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, stride_bytes, vz, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)i;
                remaining -= vl;
            }
        }
    }
}
