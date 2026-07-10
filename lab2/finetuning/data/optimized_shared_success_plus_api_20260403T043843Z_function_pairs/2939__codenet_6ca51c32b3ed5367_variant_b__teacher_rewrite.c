/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2939
 * Dataset record id: teacher::codenet_6ca51c32b3ed5367_variant_b::grounded_direct_v1
 * sample_id: codenet_6ca51c32b3ed5367_variant_b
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
void build_stride_influence_map(const float *grid, int rows, int cols, float threshold, float *influence) {
    if (!grid || !influence || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            influence[base + c] = 0.0f;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * cols;
        for (int j = 0; j < cols; ++j) {
            float anchor = grid[row_base + j];
            if (anchor >= threshold) {
                influence[row_base + j] += anchor;

                int row_step = i + 1;
                int col_step = j + 1;

                for (int r = i + row_step; r < rows; r += row_step) {
                    int target_base = r * cols;
                    int dr = r - i;
                    for (int c = j + col_step; c < cols; c += col_step) {
                        int dc = c - j;
                        float weight = 1.0f / (1.0f + (float)(dr + dc));
                        influence[target_base + c] += anchor * weight;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_stride_influence_map(const float *grid, int rows, int cols, float threshold, float *influence)
{
    if (!grid || !influence || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(influence + base + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int row_base = i * cols;
        for (int j = 0; j < cols; ++j) {
            float anchor = grid[row_base + j];
            if (anchor >= threshold) {
                influence[row_base + j] += anchor;

                int row_step = i + 1;
                int col_step = j + 1;

                for (int r = i + row_step; r < rows; r += row_step) {
                    int target_base = r * cols;
                    int dr = r - i;
                    int c_start = j + col_step;

                    if (col_step == 1) {
                        int c = c_start;
                        while (c < cols) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                            vuint32m1_t vdc = __riscv_vadd_vx_u32m1(vid, (unsigned)c, vl);
                            vuint32m1_t vsum = __riscv_vadd_vx_u32m1(vdc, (unsigned)dr, vl);
                            vfloat32m1_t vsum_f = __riscv_vfcvt_f_xu_v_f32m1(vsum, vl);
                            vfloat32m1_t vden = __riscv_vfadd_vf_f32m1(vsum_f, 1.0f, vl);

                            vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
                            vfloat32m1_t vweight = __riscv_vfdiv_vv_f32m1(vone, vden, vl);
                            vfloat32m1_t vcontrib = __riscv_vfmul_vf_f32m1(vweight, anchor, vl);

                            vfloat32m1_t v_old = __riscv_vle32_v_f32m1(influence + target_base + c, vl);
                            vfloat32m1_t v_new = __riscv_vfadd_vv_f32m1(v_old, vcontrib, vl);
                            __riscv_vse32_v_f32m1(influence + target_base + c, v_new, vl);
                            c += (int)vl;
                        }
                    } else {
                        for (int c = c_start; c < cols; c += col_step) {
                            int dc = c - j;
                            float weight = 1.0f / (1.0f + (float)(dr + dc));
                            influence[target_base + c] += anchor * weight;
                        }
                    }
                }
            }
        }
    }
}
