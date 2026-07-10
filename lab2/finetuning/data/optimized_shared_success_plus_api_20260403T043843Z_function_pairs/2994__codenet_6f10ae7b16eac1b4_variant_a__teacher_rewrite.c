/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2994
 * Dataset record id: teacher::codenet_6f10ae7b16eac1b4_variant_a::grounded_direct_v1
 * sample_id: codenet_6f10ae7b16eac1b4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
float polygon_side_penalty_strided(const float *x, const float *y, int n, float xp, float yp, float *penalty, int stride) {
    if (x == 0 || y == 0 || penalty == 0 || n < 3 || stride < 1) {
        return -1.0f;
    }

    float total = 0.0f;
    int mismatch = 0;

    for (int i = 0; i < n; ++i) {
        int i1 = (i + 1) % n;
        int i2 = (i + 2) % n;

        float ex = x[i1] - x[i];
        float ey = y[i1] - y[i];
        float cross_next = ex * (y[i2] - y[i]) - ey * (x[i2] - x[i]);
        float cross_point = ex * (yp - y[i]) - ey * (xp - x[i]);
        float score = cross_next * cross_point;

        int out = i * stride;
        if (score < 0.0f) {
            penalty[out] = -score;
            total += penalty[out];
            ++mismatch;
        } else {
            penalty[out] = 0.25f * score;
            total += penalty[out];
        }
    }

    float avg = total / (float)n;
    float norm = (mismatch > 0) ? (1.0f / (float)mismatch) : (1.0f / (float)n);

    for (int i = 0; i < n; ++i) {
        int out = i * stride;
        if (penalty[out] > avg) {
            penalty[out] *= norm;
        } else {
            penalty[out] += (avg - penalty[out]) * 0.5f * norm;
        }
    }

    return avg + (float)mismatch;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float polygon_side_penalty_strided(const float *x, const float *y, int n, float xp, float yp, float *penalty, int stride)
{
    if (x == 0 || y == 0 || penalty == 0 || n < 3 || stride < 1) {
        return -1.0f;
    }

    float total = 0.0f;
    int mismatch = 0;

    int vec_end = n - 2;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    if (vec_end > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)vec_end);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < vec_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - i));

            vfloat32m1_t xi = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t yi = __riscv_vle32_v_f32m1(y + i, vl);
            vfloat32m1_t xi1 = __riscv_vle32_v_f32m1(x + i + 1, vl);
            vfloat32m1_t yi1 = __riscv_vle32_v_f32m1(y + i + 1, vl);
            vfloat32m1_t xi2 = __riscv_vle32_v_f32m1(x + i + 2, vl);
            vfloat32m1_t yi2 = __riscv_vle32_v_f32m1(y + i + 2, vl);

            vfloat32m1_t ex = __riscv_vfsub_vv_f32m1(xi1, xi, vl);
            vfloat32m1_t ey = __riscv_vfsub_vv_f32m1(yi1, yi, vl);

            vfloat32m1_t dy2 = __riscv_vfsub_vv_f32m1(yi2, yi, vl);
            vfloat32m1_t dx2 = __riscv_vfsub_vv_f32m1(xi2, xi, vl);
            vfloat32m1_t cross_next = __riscv_vfmul_vv_f32m1(ex, dy2, vl);
            cross_next = __riscv_vfsub_vv_f32m1(cross_next, __riscv_vfmul_vv_f32m1(ey, dx2, vl), vl);

            vfloat32m1_t dyp = __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(yp, vl), yi, vl);
            vfloat32m1_t dxp = __riscv_vfsub_vv_f32m1(__riscv_vfmv_v_f_f32m1(xp, vl), xi, vl);
            vfloat32m1_t cross_point = __riscv_vfmul_vv_f32m1(ex, dyp, vl);
            cross_point = __riscv_vfsub_vv_f32m1(cross_point, __riscv_vfmul_vv_f32m1(ey, dxp, vl), vl);

            vfloat32m1_t score = __riscv_vfmul_vv_f32m1(cross_next, cross_point, vl);
            vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(score, 0.0f, vl);

            vfloat32m1_t pen_pos = __riscv_vfmul_vf_f32m1(score, 0.25f, vl);
            vfloat32m1_t pen_neg = __riscv_vfneg_v_f32m1(score, vl);
            vfloat32m1_t pen = __riscv_vmerge_vvm_f32m1(pen_pos, pen_neg, mneg, vl);

            if (stride == 1) {
                __riscv_vse32_v_f32m1(penalty + i, pen, vl);
            } else {
                __riscv_vsse32_v_f32m1(penalty + (ptrdiff_t)i * stride, byte_stride, pen, vl);
            }

            vsum = __riscv_vfadd_vv_f32m1(vsum, pen, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(mneg, vcnt, 1, vl);

            i += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsum_r = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        total = __riscv_vfmv_f_s_f32m1_f32(vsum_r);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vcnt_r = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_i, vlmax);
        mismatch = __riscv_vmv_x_s_i32m1_i32(vcnt_r);
    }

    for (int i = vec_end; i < n; ++i) {
        int i1 = (i + 1) % n;
        int i2 = (i + 2) % n;

        float ex = x[i1] - x[i];
        float ey = y[i1] - y[i];
        float cross_next = ex * (y[i2] - y[i]) - ey * (x[i2] - x[i]);
        float cross_point = ex * (yp - y[i]) - ey * (xp - x[i]);
        float score = cross_next * cross_point;

        int out = i * stride;
        float p;
        if (score < 0.0f) {
            p = -score;
            ++mismatch;
        } else {
            p = 0.25f * score;
        }
        penalty[out] = p;
        total += p;
    }

    float avg = total / (float)n;
    float norm = (mismatch > 0) ? (1.0f / (float)mismatch) : (1.0f / (float)n);

    float factor = 0.5f * norm;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vpen = (stride == 1) ? __riscv_vle32_v_f32m1(penalty + i, vl)
                                          : __riscv_vlse32_v_f32m1(penalty + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t mgt = __riscv_vmfgt_vf_f32m1_b32(vpen, avg, vl);
        vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vpen, norm, vl);

        vfloat32m1_t vavg = __riscv_vfmv_v_f_f32m1(avg, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vavg, vpen, vl);
        vfloat32m1_t vincr = __riscv_vfmul_vf_f32m1(vdiff, factor, vl);
        vfloat32m1_t velse = __riscv_vfadd_vv_f32m1(vpen, vincr, vl);

        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(velse, vscaled, mgt, vl);

        if (stride == 1) {
            __riscv_vse32_v_f32m1(penalty + i, vout, vl);
        } else {
            __riscv_vsse32_v_f32m1(penalty + (ptrdiff_t)i * stride, byte_stride, vout, vl);
        }
        i += (int)vl;
    }

    return avg + (float)mismatch;
}
