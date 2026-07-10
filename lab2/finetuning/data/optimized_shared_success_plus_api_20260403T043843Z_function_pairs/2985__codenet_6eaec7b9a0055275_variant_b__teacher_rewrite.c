/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2985
 * Dataset record id: teacher::codenet_6eaec7b9a0055275_variant_b::grounded_direct_v1
 * sample_id: codenet_6eaec7b9a0055275_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
float accumulate_triangle_patch(const float *mat, int rows, int cols, int stride,
                               const float x[3], const float y[3],
                               float xp, float yp, int radius) {
    if (!mat || !x || !y || rows < 3 || cols < 3 || stride < cols || radius < 1) {
        return 0.0f;
    }

    float vx[3];
    float vy[3];
    for (int i = 0; i < 3; ++i) {
        vx[i] = x[i] - xp;
        vy[i] = y[i] - yp;
    }

    float base_rot = 0.0f;
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        base_rot += vx[i] * vy[j] - vy[i] * vx[j];
    }

    int cx = (int)xp;
    int cy = (int)yp;
    int r0 = cy - radius;
    int r1 = cy + radius;
    int c0 = cx - radius;
    int c1 = cx + radius;

    if (r0 < 1) r0 = 1;
    if (c0 < 1) c0 = 1;
    if (r1 > rows - 2) r1 = rows - 2;
    if (c1 > cols - 2) c1 = cols - 2;

    float rot_sum = 0.0f;
    for (int r = r0; r <= r1; ++r) {
        for (int c = c0; c <= c1; ++c) {
            int idx = r * stride + c;
            float patch =
                mat[idx] + mat[idx - 1] + mat[idx + 1] +
                mat[idx - stride] + mat[idx + stride] +
                mat[idx - stride - 1] + mat[idx - stride + 1] +
                mat[idx + stride - 1] + mat[idx + stride + 1];

            float dx = (float)c - xp;
            float dy = (float)r - yp;

            float local_rot = 0.0f;
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3;
                float ex = vx[j] - vx[i];
                float ey = vy[j] - vy[i];
                float rx = dx - vx[i];
                float ry = dy - vy[i];
                local_rot += ex * ry - ey * rx;
            }

            int same_side = (base_rot >= 0.0f && local_rot >= 0.0f) ||
                            (base_rot < 0.0f && local_rot < 0.0f);
            if (same_side) {
                rot_sum += patch + 0.125f * local_rot;
            } else {
                rot_sum -= 0.25f * patch;
            }
        }
    }

    return rot_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float accumulate_triangle_patch(const float *mat, int rows, int cols, int stride, const float x[3], const float y[3], float xp, float yp, int radius)
{
    if (!mat || !x || !y || rows < 3 || cols < 3 || stride < cols || radius < 1) {
        return 0.0f;
    }

    float vx[3];
    float vy[3];
    for (int i = 0; i < 3; ++i) {
        vx[i] = x[i] - xp;
        vy[i] = y[i] - yp;
    }

    float base_rot = 0.0f;
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        base_rot += vx[i] * vy[j] - vy[i] * vx[j];
    }

    int cx = (int)xp;
    int cy = (int)yp;
    int r0 = cy - radius;
    int r1 = cy + radius;
    int c0 = cx - radius;
    int c1 = cx + radius;

    if (r0 < 1) r0 = 1;
    if (c0 < 1) c0 = 1;
    if (r1 > rows - 2) r1 = rows - 2;
    if (c1 > cols - 2) c1 = cols - 2;

    int base_nonneg = (base_rot >= 0.0f);

    float vx0 = vx[0];
    float vx1 = vx[1];
    float vx2 = vx[2];
    float vy0 = vy[0];
    float vy1 = vy[1];
    float vy2 = vy[2];

    float ex0 = vx1 - vx0;
    float ey0 = vy1 - vy0;
    float ex1 = vx2 - vx1;
    float ey1 = vy2 - vy1;
    float ex2 = vx0 - vx2;
    float ey2 = vy0 - vy2;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t v_rot_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int r = r0; r <= r1; ++r) {
        const float *row = mat + r * stride;
        float dy = (float)r - yp;
        float k0 = ex0 * (dy - vy0);
        float k1 = ex1 * (dy - vy1);
        float k2 = ex2 * (dy - vy2);

        for (int c = c0; c <= c1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c + 1));

            const float *p = row + c;
            vfloat32m1_t v_center = __riscv_vle32_v_f32m1(p, vl);
            vfloat32m1_t v_left = __riscv_vle32_v_f32m1(p - 1, vl);
            vfloat32m1_t v_right = __riscv_vle32_v_f32m1(p + 1, vl);
            vfloat32m1_t v_up = __riscv_vle32_v_f32m1(p - stride, vl);
            vfloat32m1_t v_down = __riscv_vle32_v_f32m1(p + stride, vl);
            vfloat32m1_t v_up_left = __riscv_vle32_v_f32m1(p - stride - 1, vl);
            vfloat32m1_t v_up_right = __riscv_vle32_v_f32m1(p - stride + 1, vl);
            vfloat32m1_t v_down_left = __riscv_vle32_v_f32m1(p + stride - 1, vl);
            vfloat32m1_t v_down_right = __riscv_vle32_v_f32m1(p + stride + 1, vl);

            vfloat32m1_t v_patch = __riscv_vfadd_vv_f32m1(v_center, v_left, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_right, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_up, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_down, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_up_left, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_up_right, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_down_left, vl);
            v_patch = __riscv_vfadd_vv_f32m1(v_patch, v_down_right, vl);

            vuint32m1_t v_idx = __riscv_vid_v_u32m1(vl);
            vfloat32m1_t v_dx = __riscv_vfadd_vf_f32m1(
                __riscv_vfcvt_f_xu_v_f32m1(v_idx, vl), (float)c - xp, vl);

            vfloat32m1_t v_local_rot = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t rx0 = __riscv_vfsub_vf_f32m1(v_dx, vx0, vl);
            vfloat32m1_t rx1 = __riscv_vfsub_vf_f32m1(v_dx, vx1, vl);
            vfloat32m1_t rx2 = __riscv_vfsub_vf_f32m1(v_dx, vx2, vl);
            v_local_rot = __riscv_vfadd_vv_f32m1(
                v_local_rot,
                __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(rx0, -ey0, vl), k0, vl),
                vl);
            v_local_rot = __riscv_vfadd_vv_f32m1(
                v_local_rot,
                __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(rx1, -ey1, vl), k1, vl),
                vl);
            v_local_rot = __riscv_vfadd_vv_f32m1(
                v_local_rot,
                __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(rx2, -ey2, vl), k2, vl),
                vl);

            vfloat32m1_t v_contrib = __riscv_vfmul_vf_f32m1(v_patch, -0.25f, vl);
            vfloat32m1_t v_same = __riscv_vfadd_vv_f32m1(
                v_patch, __riscv_vfmul_vf_f32m1(v_local_rot, 0.125f, vl), vl);

            vbool32_t msame;
            if (base_nonneg) {
                msame = __riscv_vmfge_vf_f32m1_b32(v_local_rot, 0.0f, vl);
            } else {
                msame = __riscv_vmflt_vf_f32m1_b32(v_local_rot, 0.0f, vl);
            }
            v_contrib = __riscv_vmerge_vvm_f32m1(v_contrib, v_same, msame, vl);
            v_rot_sum = __riscv_vfadd_vv_f32m1(v_rot_sum, v_contrib, vl);

            c += (int)vl;
        }
    }

    vfloat32m1_t v_red =
        __riscv_vfredusum_vs_f32m1_f32m1(v_rot_sum, __riscv_vfmv_v_f_f32m1(0.0f, 1), vlmax);
    float rot_sum = __riscv_vfmv_f_s_f32m1_f32(v_red);
    return rot_sum;
}
