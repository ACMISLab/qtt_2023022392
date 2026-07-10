/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2101
 * Dataset record id: teacher::codenet_4ba2b468d27864a2_variant_b::grounded_direct_v1
 * sample_id: codenet_4ba2b468d27864a2_variant_b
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
int max_block_sum_scalar(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w) {
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    int col_acc[cols];
    for (int c = 0; c < cols; ++c) {
        col_acc[c] = 0;
    }

    for (int r = 0; r < block_h; ++r) {
        for (int c = 0; c < cols; ++c) {
            col_acc[c] += matrix[r][c];
        }
    }

    long long best = 0;
    int initialized = 0;

    for (int top = 0; top + block_h <= rows; ++top) {
        if (top > 0) {
            int add_row = top + block_h - 1;
            int remove_row = top - 1;
            for (int c = 0; c < cols; ++c) {
                col_acc[c] += matrix[add_row][c] - matrix[remove_row][c];
            }
        }

        long long window_sum = 0;
        for (int c = 0; c < block_w; ++c) {
            window_sum += col_acc[c];
        }

        if (!initialized || window_sum > best) {
            best = window_sum;
            initialized = 1;
        }

        for (int right = block_w; right < cols; ++right) {
            window_sum += (long long)col_acc[right] - col_acc[right - block_w];
            if (window_sum > best) {
                best = window_sum;
            }
        }
    }

    return (int)best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_block_sum_scalar(int rows, int cols, const int matrix[rows][cols], int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 || block_h > rows || block_w > cols) {
        return 0;
    }

    int col_acc[cols];

    for (int c = 0; c < cols;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        __riscv_vse32_v_i32m1((int32_t *)&col_acc[c], __riscv_vmv_v_x_i32m1(0, vl), vl);
        c += (int)vl;
    }

    for (int r = 0; r < block_h; ++r) {
        const int *rowp = matrix[r];
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)&col_acc[c], vl);
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&rowp[c], vl);
            __riscv_vse32_v_i32m1((int32_t *)&col_acc[c], __riscv_vadd_vv_i32m1(vacc, vrow, vl), vl);
            c += (int)vl;
        }
    }

    long long best = 0;
    int initialized = 0;

    for (int top = 0; top + block_h <= rows; ++top) {
        if (top > 0) {
            int add_row = top + block_h - 1;
            int remove_row = top - 1;

            const int *addp = matrix[add_row];
            const int *remp = matrix[remove_row];
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)&col_acc[c], vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1((const int32_t *)&addp[c], vl);
                vint32m1_t vrem = __riscv_vle32_v_i32m1((const int32_t *)&remp[c], vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vadd, vl);
                vacc = __riscv_vsub_vv_i32m1(vacc, vrem, vl);
                __riscv_vse32_v_i32m1((int32_t *)&col_acc[c], vacc, vl);
                c += (int)vl;
            }
        }

        long long prefix[cols + 1];
        prefix[0] = 0;
        for (int c = 0; c < cols; ++c) {
            prefix[c + 1] = prefix[c] + (long long)col_acc[c];
        }

        const size_t win_count = (size_t)(cols - block_w + 1);
        const size_t vlmax = __riscv_vsetvl_e64m1(win_count);
        vint64m1_t vmaxv = __riscv_vmv_v_x_i64m1((int64_t)INT64_MIN, vlmax);

        size_t i = 0;
        for (; i + vlmax <= win_count; i += vlmax) {
            vint64m1_t v0 = __riscv_vle64_v_i64m1((const int64_t *)&prefix[i], vlmax);
            vint64m1_t vw = __riscv_vle64_v_i64m1((const int64_t *)&prefix[i + (size_t)block_w], vlmax);
            vint64m1_t vwin = __riscv_vsub_vv_i64m1(vw, v0, vlmax);
            vmaxv = __riscv_vmax_vv_i64m1(vmaxv, vwin, vlmax);
        }
        if (i < win_count) {
            const size_t vl = __riscv_vsetvl_e64m1(win_count - i);
            vint64m1_t v0 = __riscv_vle64_v_i64m1((const int64_t *)&prefix[i], vl);
            vint64m1_t vw = __riscv_vle64_v_i64m1((const int64_t *)&prefix[i + (size_t)block_w], vl);
            vint64m1_t vwin = __riscv_vsub_vv_i64m1(vw, v0, vl);
            vmaxv = __riscv_vmax_vv_i64m1(vmaxv, vwin, vl);
        }

        const vint64m1_t vred_init = __riscv_vmv_v_x_i64m1((int64_t)INT64_MIN, vlmax);
        const long long top_best =
            (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredmax_vs_i64m1_i64m1(vmaxv, vred_init, vlmax));

        if (!initialized || top_best > best) {
            best = top_best;
            initialized = 1;
        }
    }

    return (int)best;
}
