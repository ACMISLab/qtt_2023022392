/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1614
 * Dataset record id: teacher::codenet_397cd0635f87a94b_variant_b::grounded_direct_v1
 * sample_id: codenet_397cd0635f87a94b_variant_b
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
int block_path_accumulate(const int *matrix, int rows, int cols, int stride, int n)
{
    if (matrix == 0 || n < 0 || rows < 3 || cols < 5 || stride < cols) {
        return 0;
    }

    int total = 0;
    for (int r = 0; r < rows - 2; ++r) {
        for (int c = 2; c < cols - 2; ++c) {
            int ret = 0;
            for (int j = 0; j < 10; ++j) {
                int remain = n - j;
                if (remain < 0) {
                    continue;
                }

                int rr = r + 1 + (j / 5);
                int cc = c - 2 + (j % 5);
                int val = matrix[rr * stride + cc];
                ret += val * (remain + 1);
            }
            total += ret;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_path_accumulate(const int *matrix, int rows, int cols, int stride, int n)
{
    if (matrix == 0 || n < 0 || rows < 3 || cols < 5 || stride < cols) {
        return 0;
    }

    const int c_count = cols - 4; /* c in [2, cols-3] */
    size_t vl = __riscv_vsetvl_e32m1((size_t)c_count);
    const int step = (int)vl;
    const vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v_total = __riscv_vmv_v_x_i32m1(0, vl);
    int total_tail = 0;

    int w0 = n + 1;
    int w1 = n + 0;
    int w2 = n - 1;
    int w3 = n - 2;
    int w4 = n - 3;
    int w5 = n - 4;
    int w6 = n - 5;
    int w7 = n - 6;
    int w8 = n - 7;
    int w9 = n - 8;

    if (w0 < 0) w0 = 0;
    if (w1 < 0) w1 = 0;
    if (w2 < 0) w2 = 0;
    if (w3 < 0) w3 = 0;
    if (w4 < 0) w4 = 0;
    if (w5 < 0) w5 = 0;
    if (w6 < 0) w6 = 0;
    if (w7 < 0) w7 = 0;
    if (w8 < 0) w8 = 0;
    if (w9 < 0) w9 = 0;

    for (int r = 0; r < rows - 2; ++r) {
        const int *row1 = matrix + (r + 1) * stride;
        const int *row2 = matrix + (r + 2) * stride;

        int i = 0;
        for (; i + step <= c_count; i += step) {
            int c0 = i + 2;
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            if (w0) {
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c0 - 2)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v0, w0, vl), vl);
            }
            if (w1) {
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c0 - 1)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v1, w1, vl), vl);
            }
            if (w2) {
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c0 + 0)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v2, w2, vl), vl);
            }
            if (w3) {
                vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c0 + 1)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v3, w3, vl), vl);
            }
            if (w4) {
                vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c0 + 2)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v4, w4, vl), vl);
            }

            if (w5) {
                vint32m1_t v5 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c0 - 2)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v5, w5, vl), vl);
            }
            if (w6) {
                vint32m1_t v6 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c0 - 1)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v6, w6, vl), vl);
            }
            if (w7) {
                vint32m1_t v7 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c0 + 0)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v7, w7, vl), vl);
            }
            if (w8) {
                vint32m1_t v8 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c0 + 1)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v8, w8, vl), vl);
            }
            if (w9) {
                vint32m1_t v9 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c0 + 2)), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vmul_vx_i32m1(v9, w9, vl), vl);
            }

            v_total = __riscv_vadd_vv_i32m1(v_total, vsum, vl);
        }
        for (; i < c_count; ++i) {
            int c = i + 2;
            int ret = 0;
            for (int j = 0; j < 10; ++j) {
                int remain = n - j;
                if (remain < 0) {
                    continue;
                }

                int rr = r + 1 + (j / 5);
                int cc = c - 2 + (j % 5);
                int val = matrix[rr * stride + cc];
                ret += val * (remain + 1);
            }
            total_tail += ret;
        }
    }

    vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_total, v_zero, vl);
    return __riscv_vmv_x_s_i32m1_i32(v_red) + total_tail;
}
