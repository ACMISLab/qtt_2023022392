/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3729
 * Dataset record id: teacher::codenet_8f579d6216ee1a11_variant_b::grounded_direct_v1
 * sample_id: codenet_8f579d6216ee1a11_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int summarize_matrix_blocks(const int *matrix, int rows, int cols, int stride, int block_size, int target_sum, int *block_sums) {
    if (!matrix || !block_sums || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return 0;
    }

    int match_count = 0;
    int out_idx = 0;

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_sum = 0;
            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    block_sum += row_ptr[c];
                }
            }

            block_sums[out_idx++] = block_sum;
            if (block_sum == target_sum) {
                match_count++;
            }
        }
    }

    return match_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_matrix_blocks(const int *matrix, int rows, int cols, int stride, int block_size, int target_sum, int *block_sums)
{
    if (!matrix || !block_sums || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return 0;
    }

    int match_count = 0;
    int out_idx = 0;

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int width = c_end - bc;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            int tail_sum = 0;

            for (int r = br; r < r_end; ++r) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (long)r * (long)stride + bc);
                int remaining = width;
                const int32_t *p = row_ptr;

                while (remaining >= (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(p, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    p += (long)vlmax;
                    remaining -= (int)vlmax;
                }

                for (int c = 0; c < remaining; ++c) {
                    tail_sum += p[c];
                }
            }

            vint32m1_t vsum =
                __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
            int block_sum = __riscv_vmv_x_s_i32m1_i32(vsum) + tail_sum;

            block_sums[out_idx++] = block_sum;
            if (block_sum == target_sum) {
                match_count++;
            }
        }
    }

    return match_count;
}
