/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3989
 * Dataset record id: teacher::codenet_9934fe315c112c49_variant_b::grounded_direct_v1
 * sample_id: codenet_9934fe315c112c49_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void update_blocked_matrix_with_neighbor_gradient(float *y, const float *x, const float *dy, int rows, int cols, int block, float dx) {
    if (rows < 3 || cols < 3 || block <= 0) {
        return;
    }

    for (int br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                int north = row - cols;
                int south = row + cols;

                for (int c = bc; c < c_end; ++c) {
                    int idx = row + c;
                    float neighbor_sum = x[north + c] + x[south + c] + x[idx - 1] + x[idx + 1];
                    float correction = dy[idx] + 0.125f * neighbor_sum - 0.5f * x[idx];
                    y[idx] += dx * correction;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_blocked_matrix_with_neighbor_gradient(float *y, const float *x, const float *dy, int rows, int cols, int block, float dx)
{
    if (rows < 3 || cols < 3 || block <= 0) {
        return;
    }

    for (int br = 1; br < rows - 1; br += block) {
        int r_end = br + block;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += block) {
            int c_end = bc + block;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                int row = r * cols;
                int north = row - cols;
                int south = row + cols;
                int c = bc;

                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));
                    int idx = row + c;

                    vfloat32m1_t v_north = __riscv_vle32_v_f32m1(x + north + c, vl);
                    vfloat32m1_t v_south = __riscv_vle32_v_f32m1(x + south + c, vl);
                    vfloat32m1_t v_left = __riscv_vle32_v_f32m1(x + idx - 1, vl);
                    vfloat32m1_t v_right = __riscv_vle32_v_f32m1(x + idx + 1, vl);
                    vfloat32m1_t v_center = __riscv_vle32_v_f32m1(x + idx, vl);
                    vfloat32m1_t v_dy = __riscv_vle32_v_f32m1(dy + idx, vl);
                    vfloat32m1_t v_y = __riscv_vle32_v_f32m1(y + idx, vl);

                    vfloat32m1_t v_neighbor_sum = __riscv_vfadd_vv_f32m1(v_north, v_south, vl);
                    v_neighbor_sum = __riscv_vfadd_vv_f32m1(v_neighbor_sum, v_left, vl);
                    v_neighbor_sum = __riscv_vfadd_vv_f32m1(v_neighbor_sum, v_right, vl);

                    vfloat32m1_t v_corr = __riscv_vfmul_vf_f32m1(v_neighbor_sum, 0.125f, vl);
                    v_corr = __riscv_vfadd_vv_f32m1(v_corr, v_dy, vl);

                    vfloat32m1_t v_center_half = __riscv_vfmul_vf_f32m1(v_center, 0.5f, vl);
                    v_corr = __riscv_vfsub_vv_f32m1(v_corr, v_center_half, vl);

                    vfloat32m1_t v_delta = __riscv_vfmul_vf_f32m1(v_corr, dx, vl);
                    v_y = __riscv_vfadd_vv_f32m1(v_y, v_delta, vl);

                    __riscv_vse32_v_f32m1(y + idx, v_y, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
