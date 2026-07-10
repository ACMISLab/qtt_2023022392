/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6680
 * Dataset record id: teacher::codenet_1fa8141447f50a64_simple_seed::grounded_direct_v1
 * sample_id: codenet_1fa8141447f50a64_simple_seed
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
double kaijyo(int n, const float *restrict x, float *restrict y, int m) {
    int k = 1;
    for (int i = n; i > 0; --i) {
        k *= i;
    }

    double fact = (double)k;

    for (int i = 0; i < m; ++i) {
        y[i] = (float)((double)x[i] * fact);
    }

    return fact;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double kaijyo(int n, const float *restrict x, float *restrict y, int m)
{
    int k = 1;
    for (int i = n; i > 0; --i) {
        k *= i;
    }

    double fact = (double)k;

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vfloat64m2_t vyd = __riscv_vfmul_vf_f64m2(vxd, fact, vl);
        vfloat32m1_t vy = __riscv_vfncvt_f_f_w_f32m1(vyd, vl);
        __riscv_vse32_v_f32m1(y + i, vy, vl);
        i += (int)vl;
    }

    return fact;
}
