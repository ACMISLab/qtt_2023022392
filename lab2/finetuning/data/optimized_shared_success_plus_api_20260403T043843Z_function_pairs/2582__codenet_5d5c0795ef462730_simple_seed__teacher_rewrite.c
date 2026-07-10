/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2582
 * Dataset record id: teacher::codenet_5d5c0795ef462730_simple_seed::grounded_direct_v1
 * sample_id: codenet_5d5c0795ef462730_simple_seed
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
void prime(int n, int *p) {
    int i, j;
    for (i = 0; i <= n; ++i) p[i] = 0;
    if (n >= 1) p[1] = 1;
    for (i = 2; i <= n; ++i) {
        if (!p[i]) {
            for (j = i * 2; j <= n; j += i) {
                p[j] = 1;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int n, int *p)
{
    if (n >= 0) {
        size_t len = (size_t)n + 1u;
        size_t idx = 0;
        while (idx < len) {
            size_t vl = __riscv_vsetvl_e32m1(len - idx);
            vint32m1_t vfill0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p + idx), vfill0, vl);
            idx += vl;
        }
    }

    if (n >= 1) p[1] = 1;

    for (int i = 2; i <= n; ++i) {
        if (!p[i]) {
            int j = i * 2;
            if (j > n) continue;

            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j <= n) {
                size_t remaining = (size_t)((n - j) / i) + 1u;
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(p + j), stride_bytes, vone, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
