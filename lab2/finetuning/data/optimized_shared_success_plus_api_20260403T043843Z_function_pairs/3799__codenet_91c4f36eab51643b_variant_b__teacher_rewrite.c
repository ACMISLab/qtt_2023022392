/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3799
 * Dataset record id: teacher::codenet_91c4f36eab51643b_variant_b::grounded_direct_v1
 * sample_id: codenet_91c4f36eab51643b_variant_b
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
int count_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target_sum, int assume_nonnegative) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int matches = 0;
    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            int sum = 0;
            int pruned = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = matrix + (top + r) * cols + left;
                for (int c = 0; c < block_w; ++c) {
                    sum += row_ptr[c];
                    if (assume_nonnegative && sum > target_sum) {
                        pruned = 1;
                        break;
                    }
                }
                if (pruned) {
                    break;
                }
            }
            if (!pruned && sum == target_sum) {
                ++matches;
            }
        }
    }
    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_block_sums(const int *matrix, int rows, int cols, int block_h, int block_w, int target_sum, int assume_nonnegative)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int matches = 0;
    int top_limit = rows - block_h;
    int left_limit = cols - block_w;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int top = 0; top <= top_limit; ++top) {
        for (int left = 0; left <= left_limit; ++left) {
            if (assume_nonnegative) {
                int sum = 0;
                int pruned = 0;
                for (int r = 0; r < block_h; ++r) {
                    const int *row_ptr = matrix + (top + r) * cols + left;
                    for (int c = 0; c < block_w; ++c) {
                        sum += row_ptr[c];
                        if (sum > target_sum) {
                            pruned = 1;
                            break;
                        }
                    }
                    if (pruned) {
                        break;
                    }
                }
                if (!pruned && sum == target_sum) {
                    ++matches;
                }
            } else {
                vint32m1_t vacc = vzero;
                for (int r = 0; r < block_h; ++r) {
                    const int *row_ptr = matrix + (top + r) * cols + left;
                    int c = 0;
                    while (c < block_w) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                        c += (int)vl;
                    }
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int sum = (int)__riscv_vmv_x_s_i32m1_i32(vred);
                if (sum == target_sum) {
                    ++matches;
                }
            }
        }
    }

    return matches;
}
