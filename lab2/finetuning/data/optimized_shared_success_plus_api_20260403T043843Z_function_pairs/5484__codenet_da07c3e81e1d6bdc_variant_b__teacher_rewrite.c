/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5484
 * Dataset record id: teacher::codenet_da07c3e81e1d6bdc_variant_b::grounded_direct_v1
 * sample_id: codenet_da07c3e81e1d6bdc_variant_b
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
int count_matching_neighborhoods(const int *matrix, int rows, int cols, int win_h, int win_w, int target_sum, unsigned char *match_map) {
    if (!matrix || !match_map || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0) {
        return 0;
    }

    int out_rows = rows - win_h + 1;
    int out_cols = cols - win_w + 1;
    if (out_rows <= 0 || out_cols <= 0) {
        return 0;
    }

    int hits = 0;
    int out_idx = 0;

    for (int r0 = 0; r0 < out_rows; ++r0) {
        for (int c0 = 0; c0 < out_cols; ++c0, ++out_idx) {
            int sum = 0;

            for (int br = 0; br < win_h; br += 2) {
                int r_end = br + 2;
                if (r_end > win_h) r_end = win_h;

                for (int bc = 0; bc < win_w; bc += 4) {
                    int c_end = bc + 4;
                    if (c_end > win_w) c_end = win_w;

                    for (int r = br; r < r_end; ++r) {
                        const int *row_ptr = matrix + (r0 + r) * cols + c0 + bc;
                        for (int c = bc; c < c_end; ++c) {
                            sum += row_ptr[c - bc];
                        }
                    }
                }
            }

            if (sum == target_sum) {
                match_map[out_idx] = 1;
                ++hits;
            } else {
                match_map[out_idx] = 0;
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_matching_neighborhoods(const int *matrix, int rows, int cols, int win_h, int win_w, int target_sum, unsigned char *match_map)
{
    if (!matrix || !match_map || rows <= 0 || cols <= 0 || win_h <= 0 || win_w <= 0) {
        return 0;
    }

    int out_rows = rows - win_h + 1;
    int out_cols = cols - win_w + 1;
    if (out_rows <= 0 || out_cols <= 0) {
        return 0;
    }

    int hits = 0;
    int out_idx = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r0 = 0; r0 < out_rows; ++r0) {
        for (int c0 = 0; c0 < out_cols; ++c0, ++out_idx) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int r = 0; r < win_h; ++r) {
                const int *row_ptr = matrix + (r0 + r) * cols + c0;
                int offset = 0;

                for (; offset + (int)vlmax <= win_w; offset += (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                }

                if (offset < win_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(win_w - offset));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int sum = __riscv_vmv_x_s_i32m1_i32(vred);
            if (sum == target_sum) {
                match_map[out_idx] = 1;
                ++hits;
            } else {
                match_map[out_idx] = 0;
            }
        }
    }

    return hits;
}
