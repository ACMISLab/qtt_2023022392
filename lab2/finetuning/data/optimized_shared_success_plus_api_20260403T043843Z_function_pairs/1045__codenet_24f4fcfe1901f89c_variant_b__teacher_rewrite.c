/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1045
 * Dataset record id: teacher::codenet_24f4fcfe1901f89c_variant_b::grounded_direct_v1
 * sample_id: codenet_24f4fcfe1901f89c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int rank_matrix_blocks_by_energy(const int *matrix, int rows, int cols,
                                 int block_h, int block_w,
                                 int *sorted_energy, int *sorted_block_id,
                                 int max_blocks) {
    if (!matrix || !sorted_energy || !sorted_block_id ||
        rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_blocks <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    int total_blocks = block_rows * block_cols;
    if (total_blocks <= 0) {
        return 0;
    }

    int out_count = total_blocks < max_blocks ? total_blocks : max_blocks;
    int idx = 0;

    for (int br = 0; br < block_rows && idx < out_count; ++br) {
        int r0 = br * block_h;
        for (int bc = 0; bc < block_cols && idx < out_count; ++bc) {
            int c0 = bc * block_w;
            long long energy = 0;

            for (int r = r0; r < r0 + block_h; ++r) {
                for (int c = c0; c < c0 + block_w; ++c) {
                    int center = matrix[r * cols + c];
                    int right = (c + 1 < c0 + block_w) ? matrix[r * cols + (c + 1)] : center;
                    int down = (r + 1 < r0 + block_h) ? matrix[(r + 1) * cols + c] : center;
                    int dx = right - center;
                    int dy = down - center;

                    energy += (long long)center * center
                            + (long long)dx * dx
                            + (long long)dy * dy;
                }
            }

            if (energy > 2147483647LL) {
                energy = 2147483647LL;
            }

            sorted_energy[idx] = (int)energy;
            sorted_block_id[idx] = br * block_cols + bc;
            ++idx;
        }
    }

    for (int i = 1; i < idx; ++i) {
        int key_energy = sorted_energy[i];
        int key_id = sorted_block_id[i];
        int j = i - 1;

        while (j >= 0 && sorted_energy[j] > key_energy) {
            sorted_energy[j + 1] = sorted_energy[j];
            sorted_block_id[j + 1] = sorted_block_id[j];
            --j;
        }

        sorted_energy[j + 1] = key_energy;
        sorted_block_id[j + 1] = key_id;
    }

    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rank_matrix_blocks_by_energy(const int *matrix, int rows, int cols, int block_h, int block_w, int *sorted_energy, int *sorted_block_id, int max_blocks)
{
    if (!matrix || !sorted_energy || !sorted_block_id ||
        rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || max_blocks <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    int total_blocks = block_rows * block_cols;
    if (total_blocks <= 0) {
        return 0;
    }

    int out_count = total_blocks < max_blocks ? total_blocks : max_blocks;
    int idx = 0;

    for (int br = 0; br < block_rows && idx < out_count; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;

        for (int bc = 0; bc < block_cols && idx < out_count; ++bc) {
            int c0 = bc * block_w;
            long long energy = 0;
            int vec_cols = block_w - 1;
            size_t vlmax = 0;
            vint64m2_t vacc;
            if (vec_cols > 0) {
                vlmax = __riscv_vsetvl_e32m1((size_t)vec_cols);
                vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            }

            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols + c0;
                const int *next_row_ptr = (r + 1 < r1) ? (matrix + (r + 1) * cols + c0) : row_ptr;
                int offset = 0;

                while (offset < vec_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_cols - offset));

                    vint32m1_t v_center = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                    vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + offset + 1, vl);
                    vint32m1_t v_down = (r + 1 < r1) ? __riscv_vle32_v_i32m1(next_row_ptr + offset, vl) : v_center;
                    vint32m1_t v_dx = __riscv_vsub_vv_i32m1(v_right, v_center, vl);
                    vint32m1_t v_dy = __riscv_vsub_vv_i32m1(v_down, v_center, vl);

                    vint64m2_t c64 = __riscv_vsext_vf2_i64m2(v_center, vl);
                    vint64m2_t dx64 = __riscv_vsext_vf2_i64m2(v_dx, vl);
                    vint64m2_t dy64 = __riscv_vsext_vf2_i64m2(v_dy, vl);

                    vint64m2_t c2 = __riscv_vmul_vv_i64m2(c64, c64, vl);
                    vint64m2_t dx2 = __riscv_vmul_vv_i64m2(dx64, dx64, vl);
                    vint64m2_t dy2 = __riscv_vmul_vv_i64m2(dy64, dy64, vl);

                    vint64m2_t contrib = __riscv_vadd_vv_i64m2(c2, dx2, vl);
                    contrib = __riscv_vadd_vv_i64m2(contrib, dy2, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);

                    offset += (int)vl;
                }

                {
                    int center = row_ptr[block_w - 1];
                    int down = (r + 1 < r1) ? next_row_ptr[block_w - 1] : center;
                    int dy = down - center;

                    energy += (long long)center * center
                            + (long long)dy * dy;
                }
            }

            if (vec_cols > 0) {
                size_t one = __riscv_vsetvl_e64m1(1);
                vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, one);
                size_t vl = __riscv_vsetvl_e64m2(vlmax);
                vint64m1_t vres = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vl);

                long long partial;
                __riscv_vse64_v_i64m1((int64_t *)&partial, vres, one);
                energy += partial;
            }

            if (energy > 2147483647LL) {
                energy = 2147483647LL;
            }

            sorted_energy[idx] = (int)energy;
            sorted_block_id[idx] = br * block_cols + bc;
            ++idx;
        }
    }

    for (int i = 1; i < idx; ++i) {
        int key_energy = sorted_energy[i];
        int key_id = sorted_block_id[i];
        int j = i - 1;

        while (j >= 0 && sorted_energy[j] > key_energy) {
            sorted_energy[j + 1] = sorted_energy[j];
            sorted_block_id[j + 1] = sorted_block_id[j];
            --j;
        }

        sorted_energy[j + 1] = key_energy;
        sorted_block_id[j + 1] = key_id;
    }

    return idx;
}
