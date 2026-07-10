/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5915
 * Dataset record id: teacher::codenet_fbc647061457004f_simple_seed::grounded_direct_v1
 * sample_id: codenet_fbc647061457004f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
float polyline_dist2_f32(const float *x, const float *y, int n, float *seg_out) {
    float sum = 0.0f;
    if (n <= 1) return 0.0f;
    for (int i = 1; i < n; ++i) {
        float dx = x[i] - x[i - 1];
        float dy = y[i] - y[i - 1];
        float d2 = dx * dx + dy * dy;
        seg_out[i - 1] = d2;
        sum += d2;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float polyline_dist2_f32(const float *x, const float *y, int n, float *seg_out)
{
    if (n <= 1) return 0.0f;

    size_t vl0 = __riscv_vsetvl_e32m1((size_t)(n - 1));
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl0);

    for (int i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vx_prev = __riscv_vle32_v_f32m1(x + i - 1, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vy_prev = __riscv_vle32_v_f32m1(y + i - 1, vl);

        vfloat32m1_t vdx = __riscv_vfsub_vv_f32m1(vx, vx_prev, vl);
        vfloat32m1_t vdy = __riscv_vfsub_vv_f32m1(vy, vy_prev, vl);

        vfloat32m1_t vdx2 = __riscv_vfmul_vv_f32m1(vdx, vdx, vl);
        vfloat32m1_t vdy2 = __riscv_vfmul_vv_f32m1(vdy, vdy, vl);
        vfloat32m1_t vd2 = __riscv_vfadd_vv_f32m1(vdx2, vdy2, vl);

        __riscv_vse32_v_f32m1(seg_out + (i - 1), vd2, vl);
        v_sum = __riscv_vfadd_vv_f32m1(v_sum, vd2, vl);

        i += (int)vl;
    }

    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl0);
    vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, v_zero, vl0);
    return __riscv_vfmv_f_s_f32m1_f32(v_red);
}
