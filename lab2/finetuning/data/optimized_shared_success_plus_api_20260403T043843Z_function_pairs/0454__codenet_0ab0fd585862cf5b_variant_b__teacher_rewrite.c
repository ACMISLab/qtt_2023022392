/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0454
 * Dataset record id: teacher::codenet_0ab0fd585862cf5b_variant_b::grounded_direct_v1
 * sample_id: codenet_0ab0fd585862cf5b_variant_b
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
long long tiled_prefix_path_score(int rows, int cols, const int weight[rows][cols], long long dp[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dp[i][j] = 0;
        }
    }

    dp[0][0] = weight[0][0];
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            if (i == 0 && j == 0) {
                continue;
            }
            long long from_up = (i > 0) ? dp[i - 1][j] : 0;
            long long from_left = (j > 0) ? dp[i][j - 1] : 0;
            long long overlap = (i > 0 && j > 0) ? (dp[i - 1][j - 1] / 2) : 0;
            dp[i][j] = from_up + from_left - overlap + weight[i][j];
        }
    }

    long long score = 0;
    for (int bi = 0; bi < rows; bi += 3) {
        for (int bj = 0; bj < cols; bj += 3) {
            long long block_sum = 0;
            for (int i = bi; i < bi + 3 && i < rows; ++i) {
                for (int j = bj; j < bj + 3 && j < cols; ++j) {
                    long long local = dp[i][j];
                    if (i > 0) local += dp[i - 1][j];
                    if (j > 0) local += dp[i][j - 1];
                    block_sum += local;
                }
            }
            score += block_sum;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long tiled_prefix_path_score(int rows, int cols, const int weight[rows][cols],
                                 long long dp[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    dp[0][0] = (long long)weight[0][0];
    for (int j = 1; j < cols; ++j) {
        dp[0][j] = dp[0][j - 1] + (long long)weight[0][j];
    }

    for (int i = 1; i < rows; ++i) {
        dp[i][0] = dp[i - 1][0] + (long long)weight[i][0];
        for (int j = 1; j < cols; ++j) {
            long long from_up = dp[i - 1][j];
            long long from_left = dp[i][j - 1];
            long long overlap = dp[i - 1][j - 1] / 2;
            dp[i][j] = from_up + from_left - overlap + (long long)weight[i][j];
        }
    }

    long long score = 0;
    for (int i = 0; i < rows; ++i) {
        const long long *row = dp[i];
        const long long *prev = (i > 0) ? dp[i - 1] : 0;

        long long local0 = row[0];
        if (prev) {
            local0 += prev[0];
        }
        score += local0;

        if (cols <= 1) {
            continue;
        }

        size_t j = 1;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)(cols - 1));
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        while (j + vlmax <= (size_t)cols) {
            vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)&row[j], vlmax);
            vint64m1_t vleft =
                __riscv_vle64_v_i64m1((const int64_t *)&row[j - 1], vlmax);
            vint64m1_t vlocal = __riscv_vadd_vv_i64m1(vcur, vleft, vlmax);
            if (prev) {
                vint64m1_t vup =
                    __riscv_vle64_v_i64m1((const int64_t *)&prev[j], vlmax);
                vlocal = __riscv_vadd_vv_i64m1(vlocal, vup, vlmax);
            }
            vacc = __riscv_vadd_vv_i64m1(vacc, vlocal, vlmax);
            j += vlmax;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
        int64_t reduced[1];
        __riscv_vse64_v_i64m1(reduced, vred, 1);
        score += (long long)reduced[0];

        size_t tail = (size_t)cols - j;
        if (tail) {
            size_t vl = __riscv_vsetvl_e64m1(tail);
            vint64m1_t vcur = __riscv_vle64_v_i64m1((const int64_t *)&row[j], vl);
            vint64m1_t vleft =
                __riscv_vle64_v_i64m1((const int64_t *)&row[j - 1], vl);
            vint64m1_t vlocal = __riscv_vadd_vv_i64m1(vcur, vleft, vl);
            if (prev) {
                vint64m1_t vup =
                    __riscv_vle64_v_i64m1((const int64_t *)&prev[j], vl);
                vlocal = __riscv_vadd_vv_i64m1(vlocal, vup, vl);
            }
            vint64m1_t vzero2 = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vred2 = __riscv_vredsum_vs_i64m1_i64m1(vlocal, vzero2, vl);
            __riscv_vse64_v_i64m1(reduced, vred2, 1);
            score += (long long)reduced[0];
        }
    }

    return score;
}
