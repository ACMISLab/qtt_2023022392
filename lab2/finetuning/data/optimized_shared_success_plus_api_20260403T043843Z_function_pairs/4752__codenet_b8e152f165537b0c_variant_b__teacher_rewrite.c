/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4752
 * Dataset record id: teacher::codenet_b8e152f165537b0c_variant_b::grounded_direct_v1
 * sample_id: codenet_b8e152f165537b0c_variant_b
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
int neighborhood_min_accumulate(const int *grid, int rows, int cols, int *out) {
    if (!grid || !out || rows < 3 || cols < 3) {
        return 0;
    }

    int out_cols = cols - 2;
    int total = 0;

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int min_val = grid[(r - 1) * cols + (c - 1)];
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int v = grid[base + (c + dc)];
                    if (v < min_val) {
                        min_val = v;
                    }
                }
            }
            out[(r - 1) * out_cols + (c - 1)] = min_val;
            total += min_val;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_min_accumulate(const int *grid, int rows, int cols, int *out)
{
    if (!grid || !out || rows < 3 || cols < 3) {
        return 0;
    }

    int out_cols = cols - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int c = 0;
        int *out_row = out + (r - 1) * out_cols;

        while (c < out_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));

            const int *row_m1 = grid + (r - 1) * cols + c;
            const int *row_0  = grid + r * cols + c;
            const int *row_p1 = grid + (r + 1) * cols + c;

            vint32m1_t vmin = __riscv_vle32_v_i32m1(row_m1 + 0, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_m1 + 2, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_0 + 0, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_0 + 1, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_0 + 2, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_p1 + 0, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);
            v = __riscv_vle32_v_i32m1(row_p1 + 2, vl);
            vmin = __riscv_vmin_vv_i32m1(vmin, v, vl);

            __riscv_vse32_v_i32m1(out_row + c, vmin, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmin, vl);

            c += (int)vl;
        }
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum_buf[1];
    __riscv_vse32_v_i32m1(sum_buf, vsum, 1);
    return sum_buf[0];
}
