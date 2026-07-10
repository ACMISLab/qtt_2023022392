/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2640
 * Dataset record id: teacher::codenet_607532770e104d23_variant_b::grounded_direct_v1
 * sample_id: codenet_607532770e104d23_variant_b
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
void prime_window_accumulate(int rows, int cols,
                             const int isprime[rows][cols],
                             int window_h, int window_w,
                             int out[rows][cols]) {
    int r, c, rr;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (window_h <= 0 || window_w <= 0) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                out[r][c] = 0;
            }
        }
        return;
    }

    for (r = 0; r < rows; ++r) {
        int row_prefix = 0;
        for (c = 0; c < cols; ++c) {
            row_prefix += (isprime[r][c] != 0) ? 1 : 0;
            out[r][c] = row_prefix;
        }
    }

    for (r = rows - 1; r >= 0; --r) {
        int r0 = r - window_h + 1;
        if (r0 < 0) {
            r0 = 0;
        }

        for (c = cols - 1; c >= 0; --c) {
            int c0 = c - window_w + 1;
            int sum = 0;

            if (c0 < 0) {
                c0 = 0;
            }

            for (rr = r0; rr <= r; ++rr) {
                int right = out[rr][c];
                int left = (c0 > 0) ? out[rr][c0 - 1] : 0;
                sum += right - left;
            }

            out[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_window_accumulate(int rows, int cols,
                             const int isprime[rows][cols],
                             int window_h, int window_w,
                             int out[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (window_h <= 0 || window_w <= 0) {
        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)&out[r][c], vzero, vl);
                c += (int)vl;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_prefix = 0;
        for (int c = 0; c < cols; ++c) {
            row_prefix += (isprime[r][c] != 0) ? 1 : 0;
            out[r][c] = row_prefix;
        }
    }

    int tmp[cols];
    int w = window_w;
    if (w > cols) {
        w = cols;
    }

    for (int r = rows - 1; r >= 0; --r) {
        int r0 = r - window_h + 1;
        if (r0 < 0) {
            r0 = 0;
        }

        int c = 0;
        while (c < w) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(w - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r; ++rr) {
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&out[rr][c], vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(tmp + c), vacc, vl);
            c += (int)vl;
        }

        c = w;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r; ++rr) {
                const int32_t *row = (const int32_t *)&out[rr][0];
                vint32m1_t vright = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (c - window_w), vl);
                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vright, vleft, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vdiff, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(tmp + c), vacc, vl);
            c += (int)vl;
        }

        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[r][c], v, vl);
            c += (int)vl;
        }
    }
}
