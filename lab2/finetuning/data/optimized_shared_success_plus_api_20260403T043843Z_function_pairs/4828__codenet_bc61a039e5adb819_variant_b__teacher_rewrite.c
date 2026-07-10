/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4828
 * Dataset record id: teacher::codenet_bc61a039e5adb819_variant_b::grounded_direct_v1
 * sample_id: codenet_bc61a039e5adb819_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int count_odd_sum_submatrices(int rows, int cols, const int matrix[rows][cols]) {
    const long long modulo = 1000000007LL;
    long long result = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int top = 0; top < rows; ++top) {
        long long col_acc[cols];
        for (int c = 0; c < cols; ++c) {
            col_acc[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                col_acc[c] += matrix[bottom][c];
            }

            long long prefix = 0;
            long long even_prefix_count = 1;
            long long odd_prefix_count = 0;

            for (int c = 0; c < cols; ++c) {
                prefix += col_acc[c];
                if (prefix % 2LL == 0) {
                    result += odd_prefix_count;
                    even_prefix_count++;
                } else {
                    result += even_prefix_count;
                    odd_prefix_count++;
                }
                if (result >= modulo) {
                    result %= modulo;
                }
            }
        }
    }

    return (int)(result % modulo);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_odd_sum_submatrices(int rows, int cols, const int matrix[rows][cols])
{
    const long long modulo = 1000000007LL;
    long long result = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int top = 0; top < rows; ++top) {
        int col_acc[cols];

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&col_acc[c], vzero, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1(&col_acc[c], vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(&matrix[bottom][c], vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                __riscv_vse32_v_i32m1(&col_acc[c], vacc, vl);
                c += (int)vl;
            }

            int prefix_parity = 0;
            long long even_prefix_count = 1;
            long long odd_prefix_count = 0;

            for (int c = 0; c < cols; ++c) {
                prefix_parity ^= (col_acc[c] & 1);
                if (prefix_parity == 0) {
                    result += odd_prefix_count;
                    ++even_prefix_count;
                } else {
                    result += even_prefix_count;
                    ++odd_prefix_count;
                }
                if (result >= modulo) {
                    result -= modulo;
                    if (result >= modulo) {
                        result %= modulo;
                    }
                }
            }
        }
    }

    return (int)(result % modulo);
}
