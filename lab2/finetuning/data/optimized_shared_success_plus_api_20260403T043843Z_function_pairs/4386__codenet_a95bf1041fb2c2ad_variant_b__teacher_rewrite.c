/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4386
 * Dataset record id: teacher::codenet_a95bf1041fb2c2ad_variant_b::grounded_direct_v1
 * sample_id: codenet_a95bf1041fb2c2ad_variant_b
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
int neighborhood_popcount_map(const unsigned int *input, int rows, int cols, int in_stride, int *output, int out_stride) {
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return -1;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;

            int total_bits = 0;
            int rr = r_begin;
            while (rr <= r_end) {
                const unsigned int *row_ptr = input + rr * in_stride;
                int cc = c_begin;
                while (cc <= c_end) {
                    unsigned int v = row_ptr[cc];
                    int cnt = 0;
                    do {
                        cnt += (int)(v & 1u);
                        v >>= 1;
                    } while (v != 0u);
                    total_bits += cnt;
                    cc++;
                }
                rr++;
            }

            output[r * out_stride + c] = total_bits;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_popcount_map(const unsigned int *input, int rows, int cols, int in_stride, int *output, int out_stride) {
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return -1;
    }

    int pc_prev[cols];
    int pc_curr[cols];
    int pc_next[cols];

    for (int r = 0; r < rows; ++r) {
        const int include_prev = (r > 0);
        const int include_next = (r + 1 < rows);

        int r_prev = include_prev ? (r - 1) : r;
        int r_next = include_next ? (r + 1) : r;

        const unsigned int *row_prev = input + (size_t)r_prev * (size_t)in_stride;
        const unsigned int *row_curr = input + (size_t)r * (size_t)in_stride;
        const unsigned int *row_next = input + (size_t)r_next * (size_t)in_stride;
        int *out_row = output + (size_t)r * (size_t)out_stride;

        for (int c = 0; c < cols; ++c) {
            pc_prev[c] = __builtin_popcount(row_prev[c]);
            pc_curr[c] = __builtin_popcount(row_curr[c]);
            pc_next[c] = __builtin_popcount(row_next[c]);
        }

        if (cols == 1) {
            int sum = pc_curr[0];
            if (include_prev) sum += pc_prev[0];
            if (include_next) sum += pc_next[0];
            out_row[0] = sum;
            continue;
        }

        {
            int sum = pc_curr[0] + pc_curr[1];
            if (include_prev) sum += pc_prev[0] + pc_prev[1];
            if (include_next) sum += pc_next[0] + pc_next[1];
            out_row[0] = sum;
        }

        if (cols > 2) {
            size_t remaining = (size_t)(cols - 2);
            int cc = 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                vint32m1_t c_l = __riscv_vle32_v_i32m1((const int32_t *)(pc_curr + cc - 1), vl);
                vint32m1_t c_c = __riscv_vle32_v_i32m1((const int32_t *)(pc_curr + cc), vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1((const int32_t *)(pc_curr + cc + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(c_l, c_c, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c_r, vl);

                if (include_prev) {
                    vint32m1_t p_l = __riscv_vle32_v_i32m1((const int32_t *)(pc_prev + cc - 1), vl);
                    vint32m1_t p_c = __riscv_vle32_v_i32m1((const int32_t *)(pc_prev + cc), vl);
                    vint32m1_t p_r = __riscv_vle32_v_i32m1((const int32_t *)(pc_prev + cc + 1), vl);
                    sum = __riscv_vadd_vv_i32m1(sum, p_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, p_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, p_r, vl);
                }

                if (include_next) {
                    vint32m1_t n_l = __riscv_vle32_v_i32m1((const int32_t *)(pc_next + cc - 1), vl);
                    vint32m1_t n_c = __riscv_vle32_v_i32m1((const int32_t *)(pc_next + cc), vl);
                    vint32m1_t n_r = __riscv_vle32_v_i32m1((const int32_t *)(pc_next + cc + 1), vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n_l, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n_c, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, n_r, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + cc), sum, vl);

                cc += (int)vl;
                remaining -= vl;
            }
        }

        {
            int last = cols - 1;
            int sum = pc_curr[last - 1] + pc_curr[last];
            if (include_prev) sum += pc_prev[last - 1] + pc_prev[last];
            if (include_next) sum += pc_next[last - 1] + pc_next[last];
            out_row[last] = sum;
        }
    }

    return 0;
}
