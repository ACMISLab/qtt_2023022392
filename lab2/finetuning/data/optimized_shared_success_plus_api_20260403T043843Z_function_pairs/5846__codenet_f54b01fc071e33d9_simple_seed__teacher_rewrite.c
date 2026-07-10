/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5846
 * Dataset record id: teacher::codenet_f54b01fc071e33d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_f54b01fc071e33d9_simple_seed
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
double path_segment_lengths_sorted(const float *x, const float *y, float *seg, int n) {
    double sqrt(double);
    if (n <= 1) return 0.0;
    double sum = 0.0;
    for (int i = 1; i < n; ++i) {
        float dx = x[i] - x[i - 1];
        float dy = y[i] - y[i - 1];
        float d = (float)sqrt((double)dx * (double)dx + (double)dy * (double)dy);
        seg[i - 1] = d;
        sum += (double)d;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double path_segment_lengths_sorted(const float *x, const float *y, float *seg, int n)
{
    double sqrt(double);

    if (n <= 1) {
        return 0.0;
    }

    {
        uintptr_t seg_b = (uintptr_t)seg;
        uintptr_t seg_e = seg_b + (uintptr_t)(n - 1) * (uintptr_t)sizeof(float);
        uintptr_t x_b = (uintptr_t)x;
        uintptr_t x_e = x_b + (uintptr_t)n * (uintptr_t)sizeof(float);
        uintptr_t y_b = (uintptr_t)y;
        uintptr_t y_e = y_b + (uintptr_t)n * (uintptr_t)sizeof(float);

        int overlap_x = (seg_b < x_e) && (x_b < seg_e);
        int overlap_y = (seg_b < y_e) && (y_b < seg_e);
        if (overlap_x || overlap_y) {
            double sum = 0.0;
            for (int i = 1; i < n; ++i) {
                float dx = x[i] - x[i - 1];
                float dy = y[i] - y[i - 1];
                float d = (float)sqrt((double)dx * (double)dx + (double)dy * (double)dy);
                seg[i - 1] = d;
                sum += (double)d;
            }
            return sum;
        }
    }

    int m = n - 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int s = 0; s < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - s));

        vfloat32m1_t vx0 = __riscv_vle32_v_f32m1(x + s, vl);
        vfloat32m1_t vx1 = __riscv_vle32_v_f32m1(x + (s + 1), vl);
        vfloat32m1_t vy0 = __riscv_vle32_v_f32m1(y + s, vl);
        vfloat32m1_t vy1 = __riscv_vle32_v_f32m1(y + (s + 1), vl);

        vfloat32m1_t vdx = __riscv_vfsub_vv_f32m1(vx1, vx0, vl);
        vfloat32m1_t vdy = __riscv_vfsub_vv_f32m1(vy1, vy0, vl);

        vfloat64m2_t vdx_d = __riscv_vfwcvt_f_f_v_f64m2(vdx, vl);
        vfloat64m2_t vdy_d = __riscv_vfwcvt_f_f_v_f64m2(vdy, vl);
        vfloat64m2_t vdx2 = __riscv_vfmul_vv_f64m2(vdx_d, vdx_d, vl);
        vfloat64m2_t vdy2 = __riscv_vfmul_vv_f64m2(vdy_d, vdy_d, vl);

        vfloat64m2_t vlen2 = __riscv_vfadd_vv_f64m2(vdx2, vdy2, vl);
        vfloat64m2_t vlen = __riscv_vfsqrt_v_f64m2(vlen2, vl);
        vfloat32m1_t vd = __riscv_vfncvt_f_f_w_f32m1(vlen, vl);

        __riscv_vse32_v_f32m1(seg + s, vd, vl);

        vfloat64m2_t vd_d = __riscv_vfwcvt_f_f_v_f64m2(vd, vl);
        vsum = __riscv_vfadd_vv_f64m2(vsum, vd_d, vl);

        s += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
