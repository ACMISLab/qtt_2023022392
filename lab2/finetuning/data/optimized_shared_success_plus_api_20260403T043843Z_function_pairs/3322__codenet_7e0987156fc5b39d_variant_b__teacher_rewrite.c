/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3322
 * Dataset record id: teacher::codenet_7e0987156fc5b39d_variant_b::grounded_direct_v1
 * sample_id: codenet_7e0987156fc5b39d_variant_b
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
int find_balanced_column_split(const float *matrix, int rows, int cols, int *chosen_mask, double *objective, float *left_accum, float *right_accum) {
    if (!matrix || !chosen_mask || !objective || rows <= 0 || cols <= 1 || cols > 15) {
        return -1;
    }

    int total_masks = 1 << cols;
    double best_error = 1.0e300;
    int best_mask = 1;

    for (int mask = 1; mask < total_masks - 1; ++mask) {
        double error = 0.0;

        for (int i = 0; i < rows; ++i) {
            const float *row = matrix + i * cols;
            double left_sum = 0.0;
            double right_sum = 0.0;

            for (int j = 0; j < cols; ++j) {
                if (mask & (1 << j)) {
                    left_sum += row[j];
                } else {
                    right_sum += row[j];
                }
            }

            double diff = left_sum - right_sum;
            error += diff * diff;
        }

        if (error < best_error) {
            best_error = error;
            best_mask = mask;
        }
    }

    *chosen_mask = best_mask;
    *objective = best_error;

    if (left_accum || right_accum) {
        for (int i = 0; i < rows; ++i) {
            const float *row = matrix + i * cols;
            double left_sum = 0.0;
            double right_sum = 0.0;

            for (int j = 0; j < cols; ++j) {
                if (best_mask & (1 << j)) {
                    left_sum += row[j];
                } else {
                    right_sum += row[j];
                }
            }

            if (left_accum) {
                left_accum[i] = (float)left_sum;
            }
            if (right_accum) {
                right_accum[i] = (float)right_sum;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_balanced_column_split(const float *matrix, int rows, int cols, int *chosen_mask, double *objective, float *left_accum, float *right_accum)
{
    if (!matrix || !chosen_mask || !objective || rows <= 0 || cols <= 1 || cols > 15) {
        return -1;
    }

    int total_masks = 1 << cols;
    double best_error = 1.0e300;
    int best_mask = 1;

    size_t vl = __riscv_vsetvl_e32m4((size_t)cols);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vuint32m4_t vcolbit = __riscv_vsll_vv_u32m4(__riscv_vmv_v_x_u32m4(1u, vl), vid, vl);

    for (int mask = 1; mask < total_masks - 1; ++mask) {
        double error = 0.0;

        vuint32m4_t vmask = __riscv_vmv_v_x_u32m4((uint32_t)mask, vl);
        vbool8_t sel = __riscv_vmsne_vx_u32m4_b8(__riscv_vand_vv_u32m4(vcolbit, vmask, vl), 0u, vl);
        vfloat64m8_t vsign = __riscv_vfmv_v_f_f64m8(-1.0, vl);
        vsign = __riscv_vfmerge_vfm_f64m8(vsign, 1.0, sel, vl);

        for (int i = 0; i < rows; ++i) {
            const float *row = matrix + (size_t)i * (size_t)cols;
            vfloat32m4_t vx = __riscv_vle32_v_f32m4(row, vl);
            vfloat64m8_t vxd = __riscv_vfwcvt_f_f_v_f64m8(vx, vl);
            vfloat64m8_t vdiff = __riscv_vfmul_vv_f64m8(vxd, vsign, vl);
            vfloat64m1_t vdiff_sum = __riscv_vfredosum_vs_f64m8_f64m1(vdiff, __riscv_vfmv_v_f_f64m1(0.0, 1), vl);
            double diff = 0.0;
            __riscv_vse64_v_f64m1(&diff, vdiff_sum, 1);
            error += diff * diff;
        }

        if (error < best_error) {
            best_error = error;
            best_mask = mask;
        }
    }

    *chosen_mask = best_mask;
    *objective = best_error;

    if (left_accum || right_accum) {
        vuint32m4_t vmask = __riscv_vmv_v_x_u32m4((uint32_t)best_mask, vl);
        vbool8_t sel = __riscv_vmsne_vx_u32m4_b8(__riscv_vand_vv_u32m4(vcolbit, vmask, vl), 0u, vl);
        vbool8_t nsel = __riscv_vmnot_m_b8(sel, vl);

        for (int i = 0; i < rows; ++i) {
            const float *row = matrix + (size_t)i * (size_t)cols;
            vfloat32m4_t vx = __riscv_vle32_v_f32m4(row, vl);
            vfloat64m8_t vxd = __riscv_vfwcvt_f_f_v_f64m8(vx, vl);

            vfloat64m8_t vleft = __riscv_vfmerge_vfm_f64m8(vxd, 0.0, nsel, vl);
            vfloat64m8_t vright = __riscv_vfmerge_vfm_f64m8(vxd, 0.0, sel, vl);

            vfloat64m1_t vlsum = __riscv_vfredosum_vs_f64m8_f64m1(vleft, __riscv_vfmv_v_f_f64m1(0.0, 1), vl);
            vfloat64m1_t vrsum = __riscv_vfredosum_vs_f64m8_f64m1(vright, __riscv_vfmv_v_f_f64m1(0.0, 1), vl);

            double left_sum = 0.0;
            double right_sum = 0.0;
            __riscv_vse64_v_f64m1(&left_sum, vlsum, 1);
            __riscv_vse64_v_f64m1(&right_sum, vrsum, 1);

            if (left_accum) {
                left_accum[i] = (float)left_sum;
            }
            if (right_accum) {
                right_accum[i] = (float)right_sum;
            }
        }
    }

    return 0;
}
