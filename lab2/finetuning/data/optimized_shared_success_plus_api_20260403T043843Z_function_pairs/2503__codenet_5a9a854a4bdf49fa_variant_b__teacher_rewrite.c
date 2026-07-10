/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2503
 * Dataset record id: teacher::codenet_5a9a854a4bdf49fa_variant_b::grounded_direct_v1
 * sample_id: codenet_5a9a854a4bdf49fa_variant_b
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
int accumulate_digit_window_2d(const int *input, int rows, int cols, int stride, int *output) {
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int weight = 0;

            for (int i = 0; i <= 9; ++i) {
                int cc = c - i;
                if (cc >= 0) {
                    sum += input[r * stride + cc];
                    ++weight;

                    if (r - 1 >= 0) {
                        sum += input[(r - 1) * stride + cc];
                        ++weight;
                    }
                    if (r + 1 < rows) {
                        sum += input[(r + 1) * stride + cc];
                        ++weight;
                    }
                }
            }

            if (weight > 0) {
                output[r * stride + c] = sum / weight;
            } else {
                output[r * stride + c] = input[r * stride + c];
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_digit_window_2d(const int *input, int rows, int cols, int stride, int *output)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_cur = input + r * stride;
        const int *row_up = (r > 0) ? (input + (r - 1) * stride) : 0;
        const int *row_dn = (r + 1 < rows) ? (input + (r + 1) * stride) : 0;
        int row_factor = 1 + (row_up != 0) + (row_dn != 0);

        int colsum[cols];

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);

            if (row_up != 0) {
                vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                vs = __riscv_vadd_vv_i32m1(vs, vu, vl);
            }
            if (row_dn != 0) {
                vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                vs = __riscv_vadd_vv_i32m1(vs, vd, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(colsum + c), vs, vl);
            c += (int)vl;
        }

        int *out_row = output + r * stride;
        if (cols <= 9) {
            int rolling = 0;
            for (int c = 0; c < cols; ++c) {
                rolling += colsum[c];
                int weight = (c + 1) * row_factor;
                out_row[c] = rolling / weight;
            }
            continue;
        }

        {
            int rolling = 0;
            for (int c = 0; c < 9; ++c) {
                rolling += colsum[c];
                int weight = (c + 1) * row_factor;
                out_row[c] = rolling / weight;
            }
        }

        const int weight10 = 10 * row_factor;
        for (int c = 9; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t s0 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c), vl);
            vint32m1_t s1 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 1), vl);
            vint32m1_t s2 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 2), vl);
            vint32m1_t s3 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 3), vl);
            vint32m1_t s4 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 4), vl);
            vint32m1_t s5 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 5), vl);
            vint32m1_t s6 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 6), vl);
            vint32m1_t s7 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 7), vl);
            vint32m1_t s8 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 8), vl);
            vint32m1_t s9 = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c - 9), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s3, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s4, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s5, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s6, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s7, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s8, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s9, vl);

            vint32m1_t vout = __riscv_vdiv_vx_i32m1(sum, weight10, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vout, vl);
            c += (int)vl;
        }
    }

    return 0;
}
