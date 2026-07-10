/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1728
 * Dataset record id: teacher::codenet_3dd1bf70203b99b6_variant_b::grounded_direct_v1
 * sample_id: codenet_3dd1bf70203b99b6_variant_b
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
int build_neighborhood_prefix(const float *grid, int rows, int cols, int stride, float *fl, float *sm) {
    int tag = 0;

    if (rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        float row_acc = 0.0f;
        int idx = r * stride + 1;

        for (int c = 1; c < cols - 1; ++c) {
            float center = grid[idx];
            float up = grid[idx - stride];
            float down = grid[idx + stride];
            float left = grid[idx - 1];
            float right = grid[idx + 1];

            row_acc += center * 0.5f + (up + down + left + right) * 0.125f;
            idx++;
        }

        tag++;
        fl[tag] = row_acc;
    }

    sm[0] = 0.0f;
    if (tag >= 1) {
        sm[1] = fl[1];
    }
    for (int i = 2; i <= tag; ++i) {
        sm[i] = sm[i - 1] + fl[i];
    }

    return tag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighborhood_prefix(const float *grid, int rows, int cols, int stride, float *fl, float *sm)
{
    int tag = 0;

    if (rows < 3 || cols < 3 || stride < cols) {
        return 0;
    }

    const int inner_cols = cols - 2;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)inner_cols);

    for (int r = 1; r < rows - 1; ++r) {
        const float *row_center = grid + (ptrdiff_t)r * (ptrdiff_t)stride + 1;
        const float *row_up = row_center - stride;
        const float *row_down = row_center + stride;
        const float *row_left = row_center - 1;
        const float *row_right = row_center + 1;

        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int c = 0;
        while (c < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));

            vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(row_center + c, vl);
            vfloat32m1_t vup = __riscv_vle32_v_f32m1(row_up + c, vl);
            vfloat32m1_t vdown = __riscv_vle32_v_f32m1(row_down + c, vl);
            vfloat32m1_t vleft = __riscv_vle32_v_f32m1(row_left + c, vl);
            vfloat32m1_t vright = __riscv_vle32_v_f32m1(row_right + c, vl);

            vfloat32m1_t vud = __riscv_vfadd_vv_f32m1(vup, vdown, vl);
            vfloat32m1_t vlr = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
            vfloat32m1_t vneighbors = __riscv_vfadd_vv_f32m1(vud, vlr, vl);

            vfloat32m1_t vcenter_w = __riscv_vfmul_vf_f32m1(vcenter, 0.5f, vl);
            vfloat32m1_t vneighbors_w = __riscv_vfmul_vf_f32m1(vneighbors, 0.125f, vl);
            vfloat32m1_t vcontrib = __riscv_vfadd_vv_f32m1(vcenter_w, vneighbors_w, vl);

            vacc = __riscv_vfadd_vv_f32m1(vacc, vcontrib, vl);

            c += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float row_acc = __riscv_vfmv_f_s_f32m1_f32(vsum);

        tag++;
        fl[tag] = row_acc;
    }

    sm[0] = 0.0f;
    if (tag >= 1) {
        sm[1] = fl[1];
    }
    for (int i = 2; i <= tag; ++i) {
        sm[i] = sm[i - 1] + fl[i];
    }

    return tag;
}
