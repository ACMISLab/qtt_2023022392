/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6870
 * Dataset record id: teacher::codenet_6df468493eccfc1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_6df468493eccfc1a_simple_seed
 * split: val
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
void fact_scale_f32(const float *restrict a, float *restrict y, int len, int n) {
    double ans = 1.0;
    for (int i = 1; i <= n; ++i) {
        ans *= (double)i;
    }
    for (int i = 0; i < len; ++i) {
        y[i] = (float)((double)a[i] * ans);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fact_scale_f32(const float *restrict a, float *restrict y, int len, int n)
{
    double ans = 1.0;
    for (int i = 1; i <= n; ++i) {
        ans *= (double)i;
    }

    if (len <= 0) return;

    for (int i = 0; i < len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat64m2_t vad = __riscv_vfwcvt_f_f_v_f64m2(va, vl);
        vad = __riscv_vfmul_vf_f64m2(vad, ans, vl);
        vfloat32m1_t vy = __riscv_vfncvt_f_f_w_f32m1(vad, vl);
        __riscv_vse32_v_f32m1(y + i, vy, vl);
        i += (int)vl;
    }
}
