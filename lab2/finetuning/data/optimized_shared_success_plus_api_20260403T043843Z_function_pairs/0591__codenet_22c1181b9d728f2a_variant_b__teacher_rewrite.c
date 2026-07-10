/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0591
 * Dataset record id: teacher::codenet_22c1181b9d728f2a_variant_b::minimal_main_loop_v1
 * sample_id: codenet_22c1181b9d728f2a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int matrix_chain_locality_cost(const int *dim, int matrix_count, int rows, int cols, const int locality[rows][cols]) {
    if (dim == 0 || locality == 0 || matrix_count <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long dp[matrix_count][matrix_count];
    for (int i = 0; i < matrix_count; ++i) {
        for (int j = 0; j < matrix_count; ++j) {
            dp[i][j] = 0;
        }
    }

    for (int span = 2; span <= matrix_count; ++span) {
        for (int i = 0; i + span <= matrix_count; ++i) {
            int j = i + span - 1;
            long long best = 0;
            int has_best = 0;

            for (int k = i; k < j; ++k) {
                long long mul_cost =
                    (long long)dim[i] * (long long)dim[k + 1] * (long long)dim[j + 1];

                int center_r = (i + 2 * k + j) % rows;
                int center_c = (j + 3 * k + i) % cols;

                long long locality_penalty = 0;
                for (int rr = center_r - 1; rr <= center_r + 1; ++rr) {
                    for (int cc = center_c - 1; cc <= center_c + 1; ++cc) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            locality_penalty += locality[rr][cc];
                        }
                    }
                }

                long long total_cost =
                    dp[i][k] + dp[k + 1][j] + mul_cost + locality_penalty;

                if (!has_best || total_cost < best) {
                    best = total_cost;
                    has_best = 1;
                }
            }

            dp[i][j] = has_best ? best : 0;
        }
    }

    long long ans = dp[0][matrix_count - 1];
    if (ans > 2147483647LL) {
        return 2147483647;
    }
    if (ans < (-2147483647LL - 1LL)) {
        return -2147483647 - 1;
    }
    return (int)ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_chain_locality_cost(const int *dim, int matrix_count, int rows, int cols, const int locality[rows][cols])
{
    if (dim == 0 || locality == 0 || matrix_count <= 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long dp[matrix_count][matrix_count];
    {
        long long *dp_flat = &dp[0][0];
        const int total = matrix_count * matrix_count;
        int idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(total - idx));
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(dp_flat + idx), vzero, vl);
            idx += (int)vl;
        }
    }

    for (int span = 2; span <= matrix_count; ++span) {
        for (int i = 0; i + span <= matrix_count; ++i) {
            int j = i + span - 1;
            long long best = 0;
            int has_best = 0;

            for (int k = i; k < j; ++k) {
                long long mul_cost =
                    (long long)dim[i] * (long long)dim[k + 1] * (long long)dim[j + 1];

                int center_r = (i + 2 * k + j) % rows;
                int center_c = (j + 3 * k + i) % cols;

                long long locality_penalty = 0;
                for (int rr = center_r - 1; rr <= center_r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    int c_begin = center_c - 1;
                    int c_end = center_c + 1;
                    if (c_begin < 0) {
                        c_begin = 0;
                    }
                    if (c_end >= cols) {
                        c_end = cols - 1;
                    }
                    const int count = c_end - c_begin + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t v = __riscv_vle32_v_i32m1(&locality[rr][c_begin], vl);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, vzero, vl);
                    int32_t tmp[4];
                    __riscv_vse32_v_i32m1(tmp, red, 1);
                    locality_penalty += (long long)tmp[0];
                }

                long long total_cost =
                    dp[i][k] + dp[k + 1][j] + mul_cost + locality_penalty;

                if (!has_best || total_cost < best) {
                    best = total_cost;
                    has_best = 1;
                }
            }

            dp[i][j] = has_best ? best : 0;
        }
    }

    long long ans = dp[0][matrix_count - 1];
    if (ans > 2147483647LL) {
        return 2147483647;
    }
    if (ans < (-2147483647LL - 1LL)) {
        return -2147483647 - 1;
    }
    return (int)ans;
}
