/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4796
 * Dataset record id: teacher::codenet_bafab92dec9504ad_variant_b::grounded_direct_v1
 * sample_id: codenet_bafab92dec9504ad_variant_b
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
int count_budgeted_square_growth(const int *grid, int rows, int cols, int start_side, int max_side_cap, int sum_limit)
{
    int count = 0;

    if (!grid || rows <= 0 || cols <= 0 || max_side_cap <= 0) {
        return 0;
    }
    if (start_side < 1) {
        start_side = 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int max_down = rows - r;
            int max_right = cols - c;
            int upper = max_down < max_right ? max_down : max_right;
            long long currs = 0;
            int currd = 0;

            if (upper > max_side_cap) {
                upper = max_side_cap;
            }
            if (start_side > upper) {
                continue;
            }

            for (int i = 1; i < start_side; ++i) {
                int bottom = r + i - 1;
                int right = c + i - 1;

                for (int j = 0; j < i; ++j) {
                    currs += grid[bottom * cols + (c + j)];
                }
                for (int j = 0; j < i - 1; ++j) {
                    currs += grid[(r + j) * cols + right];
                }
            }

            for (int i = start_side; i <= upper; ++i) {
                int bottom = r + i - 1;
                int right = c + i - 1;

                for (int j = 0; j < i; ++j) {
                    currs += grid[bottom * cols + (c + j)];
                }
                for (int j = 0; j < i - 1; ++j) {
                    currs += grid[(r + j) * cols + right];
                }

                ++currd;
                if (currs <= (long long)sum_limit * currd) {
                    ++count;
                } else {
                    break;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_budgeted_square_growth(const int *grid, int rows, int cols, int start_side, int max_side_cap, int sum_limit)
{
    int count = 0;
    ptrdiff_t col_byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);

    if (!grid || rows <= 0 || cols <= 0 || max_side_cap <= 0) {
        return 0;
    }
    if (start_side < 1) {
        start_side = 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int max_down = rows - r;
            int max_right = cols - c;
            int upper = max_down < max_right ? max_down : max_right;
            long long currs = 0;
            int currd = 0;

            if (upper > max_side_cap) {
                upper = max_side_cap;
            }
            if (start_side > upper) {
                continue;
            }

            for (int i = 1; i < start_side; ++i) {
                int bottom = r + i - 1;
                int right = c + i - 1;
                const int32_t *row_ptr = (const int32_t *)(grid + bottom * cols + c);
                const int32_t *col_ptr = (const int32_t *)(grid + r * cols + right);

                size_t rem_row = (size_t)i;
                size_t vlmax_row = __riscv_vsetvl_e32m1(rem_row);
                vint32m1_t vacc_row = __riscv_vmv_v_x_i32m1(0, vlmax_row);
                while (rem_row > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem_row);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vacc_row = __riscv_vadd_vv_i32m1(vacc_row, v, vl);
                    row_ptr += vl;
                    rem_row -= vl;
                }
                vint32m1_t z_row = __riscv_vmv_v_x_i32m1(0, vlmax_row);
                vint32m1_t red_row = __riscv_vredsum_vs_i32m1_i32m1(vacc_row, z_row, vlmax_row);
                currs += (long long)__riscv_vmv_x_s_i32m1_i32(red_row);

                if (i > 1) {
                    size_t rem_col = (size_t)(i - 1);
                    size_t vlmax_col = __riscv_vsetvl_e32m1(rem_col);
                    vint32m1_t vacc_col = __riscv_vmv_v_x_i32m1(0, vlmax_col);
                    while (rem_col > 0) {
                        size_t vl = __riscv_vsetvl_e32m1(rem_col);
                        vint32m1_t v = __riscv_vlse32_v_i32m1(col_ptr, col_byte_stride, vl);
                        vacc_col = __riscv_vadd_vv_i32m1(vacc_col, v, vl);
                        col_ptr += (ptrdiff_t)vl * (ptrdiff_t)cols;
                        rem_col -= vl;
                    }
                    vint32m1_t z_col = __riscv_vmv_v_x_i32m1(0, vlmax_col);
                    vint32m1_t red_col = __riscv_vredsum_vs_i32m1_i32m1(vacc_col, z_col, vlmax_col);
                    currs += (long long)__riscv_vmv_x_s_i32m1_i32(red_col);
                }
            }

            for (int i = start_side; i <= upper; ++i) {
                int bottom = r + i - 1;
                int right = c + i - 1;
                const int32_t *row_ptr = (const int32_t *)(grid + bottom * cols + c);
                const int32_t *col_ptr = (const int32_t *)(grid + r * cols + right);

                size_t rem_row = (size_t)i;
                size_t vlmax_row = __riscv_vsetvl_e32m1(rem_row);
                vint32m1_t vacc_row = __riscv_vmv_v_x_i32m1(0, vlmax_row);
                while (rem_row > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem_row);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr, vl);
                    vacc_row = __riscv_vadd_vv_i32m1(vacc_row, v, vl);
                    row_ptr += vl;
                    rem_row -= vl;
                }
                vint32m1_t z_row = __riscv_vmv_v_x_i32m1(0, vlmax_row);
                vint32m1_t red_row = __riscv_vredsum_vs_i32m1_i32m1(vacc_row, z_row, vlmax_row);
                currs += (long long)__riscv_vmv_x_s_i32m1_i32(red_row);

                if (i > 1) {
                    size_t rem_col = (size_t)(i - 1);
                    size_t vlmax_col = __riscv_vsetvl_e32m1(rem_col);
                    vint32m1_t vacc_col = __riscv_vmv_v_x_i32m1(0, vlmax_col);
                    while (rem_col > 0) {
                        size_t vl = __riscv_vsetvl_e32m1(rem_col);
                        vint32m1_t v = __riscv_vlse32_v_i32m1(col_ptr, col_byte_stride, vl);
                        vacc_col = __riscv_vadd_vv_i32m1(vacc_col, v, vl);
                        col_ptr += (ptrdiff_t)vl * (ptrdiff_t)cols;
                        rem_col -= vl;
                    }
                    vint32m1_t z_col = __riscv_vmv_v_x_i32m1(0, vlmax_col);
                    vint32m1_t red_col = __riscv_vredsum_vs_i32m1_i32m1(vacc_col, z_col, vlmax_col);
                    currs += (long long)__riscv_vmv_x_s_i32m1_i32(red_col);
                }

                ++currd;
                if (currs <= (long long)sum_limit * (long long)currd) {
                    ++count;
                } else {
                    break;
                }
            }
        }
    }

    return count;
}
