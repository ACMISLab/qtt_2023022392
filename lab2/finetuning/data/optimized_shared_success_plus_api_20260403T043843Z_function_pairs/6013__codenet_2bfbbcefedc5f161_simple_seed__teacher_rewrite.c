/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6013
 * Dataset record id: teacher::codenet_2bfbbcefedc5f161_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2bfbbcefedc5f161_simple_seed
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
void bubble_sort_f32(float *restrict a, int n) {
    if (!a || n <= 1) return;

    for (int i = 0; i <= n - 1; i++) {
        for (int j = n - 1; j >= i + 1; j--) {
            if (a[j] < a[j - 1]) {
                float tmp = a[j];
                a[j] = a[j - 1];
                a[j - 1] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort_f32(float *restrict a, int n)
{
    if (!a || n <= 1) return;

    const ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (int)sizeof(float));

    for (int pass = 0; pass < n; ++pass) {
        const int start = pass & 1;
        const int pairs = (n - start) >> 1;
        for (int p = 0; p < pairs; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - p));

            float *base = a + start + (p << 1);
            vfloat32m1_t vleft = __riscv_vlse32_v_f32m1(base, stride_bytes, vl);
            vfloat32m1_t vright = __riscv_vlse32_v_f32m1(base + 1, stride_bytes, vl);

            vbool32_t do_swap = __riscv_vmflt_vv_f32m1_b32(vright, vleft, vl);
            vfloat32m1_t new_left = __riscv_vmerge_vvm_f32m1(vleft, vright, do_swap, vl);
            vfloat32m1_t new_right = __riscv_vmerge_vvm_f32m1(vright, vleft, do_swap, vl);

            __riscv_vsse32_v_f32m1(base, stride_bytes, new_left, vl);
            __riscv_vsse32_v_f32m1(base + 1, stride_bytes, new_right, vl);

            p += (int)vl;
        }
    }
}
