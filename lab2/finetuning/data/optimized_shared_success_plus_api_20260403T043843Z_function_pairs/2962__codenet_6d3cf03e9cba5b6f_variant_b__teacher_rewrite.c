/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2962
 * Dataset record id: teacher::codenet_6d3cf03e9cba5b6f_variant_b::grounded_direct_v1
 * sample_id: codenet_6d3cf03e9cba5b6f_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int max_block_sum_2d(const int *a, int rows, int cols, int block_h, int block_w) {
    if (a == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    if (block_h > rows) {
        block_h = rows;
    }
    if (block_w > cols) {
        block_w = cols;
    }

    int best_sum = 0;
    int has_value = 0;

    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int sum = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = a + (r0 + r) * cols + c0;
                for (int c = 0; c < block_w; ++c) {
                    sum += row_ptr[c];
                }
            }
            if (!has_value || sum > best_sum) {
                best_sum = sum;
                has_value = 1;
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_block_sum_2d(const int *a, int rows, int cols, int block_h, int block_w)
{
    if (a == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    if (block_h > rows) {
        block_h = rows;
    }
    if (block_w > cols) {
        block_w = cols;
    }

    int best_sum = 0;
    int has_value = 0;

    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            int sum = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = a + (r0 + r) * cols + c0;
                const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
                const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
                for (int c = 0; c < block_w; c += (int)vlmax) {
                    const size_t rem = (size_t)(block_w - c);
                    const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                    const vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(row_ptr + c), vlmax);
                    vacc = __riscv_vadd_vv_i32m1_m(m, vacc, v, vlmax);
                }

                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                sum += (int)__riscv_vmv_x_s_i32m1_i32(red);
            }
            if (!has_value || sum > best_sum) {
                best_sum = sum;
                has_value = 1;
            }
        }
    }

    return best_sum;
}
