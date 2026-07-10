/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6813
 * Dataset record id: teacher::codenet_56695576c8b6c1d5_variant_b::grounded_direct_v1
 * sample_id: codenet_56695576c8b6c1d5_variant_b
 * split: val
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
int count_window_sum_matches(int rows, int cols, const int matrix[rows][cols], int win_h, int win_w, int target_sum)
{
    if (rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || win_h > rows || win_w > cols) {
        return 0;
    }

    int match_count = 0;
    for (int top = 0; top <= rows - win_h; ++top) {
        for (int left = 0; left <= cols - win_w; ++left) {
            int accum = 0;
            for (int i = 0; i < win_h; ++i) {
                for (int j = 0; j < win_w; ++j) {
                    accum += matrix[top + i][left + j];
                }
            }
            if (accum == target_sum) {
                match_count++;
            }
        }
    }

    return match_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_window_sum_matches(int rows, int cols, const int matrix[rows][cols], int win_h, int win_w, int target_sum)
{
    if (rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0 || win_h > rows || win_w > cols) {
        return 0;
    }

    int match_count = 0;
    for (int top = 0; top <= rows - win_h; ++top) {
        for (int left = 0; left <= cols - win_w; ++left) {
            int accum = 0;

            for (int i = 0; i < win_h; ++i) {
                const int32_t *row_ptr = (const int32_t *)&matrix[top + i][left];
                const size_t vl = __riscv_vsetvl_e32m1((size_t)win_w);
                const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t vacc = vzero;
                int j = 0;
                const int step = (int)vl;
                for (; j + step <= win_w; j += step) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + j, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                const int tail = win_w - j;
                if (tail) {
                    const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)tail, vl);
                    vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr + j, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }

                const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
                int32_t row_sum = 0;
                __riscv_vse32_v_i32m1(&row_sum, red, 1);
                accum += row_sum;
            }

            if (accum == target_sum) {
                ++match_count;
            }
        }
    }

    return match_count;
}
