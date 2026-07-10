/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2537
 * Dataset record id: teacher::codenet_5b65d0b5d6ccd90e_simple_seed::grounded_direct_v1
 * sample_id: codenet_5b65d0b5d6ccd90e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void codenet_simple_seed_fp_v1_simple_seed(float *restrict arr, int n) {
    if (!arr || n < 0) return;

    for (int i = 0; i <= n; ++i) {
        arr[i] = 1.0f;
    }

    for (int i = 2; (long long)i * (long long)i < (long long)n; ++i) {
        if (arr[i] == 1.0f) {
            for (int m = i + i; m <= n; m += i) {
                arr[m] = (float)i;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(float *restrict arr, int n)
{
    if (!arr || n < 0) return;

    size_t total = (size_t)n + 1u;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        vfloat32m1_t v1 = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        __riscv_vse32_v_f32m1(arr + idx, v1, vl);
        idx += vl;
    }

    for (int i = 2; (long long)i * (long long)i < (long long)n; ++i) {
        if (arr[i] == 1.0f) {
            float fi = (float)i;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(float);

            for (int m = i + i; m <= n; ) {
                size_t remaining = (size_t)((n - m) / i) + 1u;
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vfloat32m1_t vfi = __riscv_vfmv_v_f_f32m1(fi, vl);
                __riscv_vsse32_v_f32m1(arr + m, byte_stride, vfi, vl);
                m += (int)vl * i;
            }
        }
    }
}
