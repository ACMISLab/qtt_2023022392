/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4723
 * Dataset record id: teacher::codenet_b74e0766726a77a6_simple_seed::grounded_direct_v1
 * sample_id: codenet_b74e0766726a77a6_simple_seed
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
long long combination_apply_scale_f32(int n, int m, const float *restrict x, float *restrict y, int len) {
    long double c = 1.0L;
    for (int i = n, k = 1; i > m; --i, ++k) {
        c *= (long double)i;
        c /= (long double)k;
    }

    const float coef = (float)c;
    for (int i = 0; i < len; ++i) {
        y[i] = x[i] * coef;
    }

    return (long long)c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long combination_apply_scale_f32(int n, int m, const float *restrict x, float *restrict y, int len)
{
    long double c = 1.0L;
    for (int i = n, k = 1; i > m; --i, ++k) {
        c *= (long double)i;
        c /= (long double)k;
    }

    const float coef = (float)c;

    if (len > 0) {
        const float *px = x;
        float *py = y;
        size_t remaining = (size_t)len;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vfloat32m8_t vx = __riscv_vle32_v_f32m8(px, vl);
            vfloat32m8_t vy = __riscv_vfmul_vf_f32m8(vx, coef, vl);
            __riscv_vse32_v_f32m8(py, vy, vl);
            px += vl;
            py += vl;
            remaining -= vl;
        }
    }

    return (long long)c;
}
