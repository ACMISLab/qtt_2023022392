/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3675
 * Dataset record id: teacher::codenet_8cc94f91d3a6c67b_simple_seed::grounded_direct_v1
 * sample_id: codenet_8cc94f91d3a6c67b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void solve(int N, int M, int dp[N + 1][M + 1]) {
    int flag = 0;
    for (int i = 1; i <= N; ++i) {
        if (!dp[i][1]) {
            flag = 1;
        }
        dp[i][1] = flag ? 0 : 1;
    }

    flag = 0;
    for (int i = 1; i <= M; ++i) {
        if (!dp[1][i]) {
            flag = 1;
        }
        dp[1][i] = flag ? 0 : 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int N, int M, int dp[N + 1][M + 1])
{
    int first0_col = N + 1;
    for (int i = 1; i <= N; ++i) {
        if (dp[i][1] == 0) {
            first0_col = i;
            break;
        }
    }
    for (int i = 1; i <= N; ++i) {
        dp[i][1] = (i < first0_col) ? 1 : 0;
    }

    int first0_row = M + 1;
    for (int j = 1; j <= M; ++j) {
        if (dp[1][j] == 0) {
            first0_row = j;
            break;
        }
    }

    int prefix = first0_row - 1;
    int suffix = M - prefix;

    int32_t *rowp = (int32_t *)&dp[1][1];
    int offset = 0;

    while (prefix > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)prefix);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(rowp + offset, vone, vl);
        offset += (int)vl;
        prefix -= (int)vl;
    }

    while (suffix > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)suffix);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(rowp + offset, vzero, vl);
        offset += (int)vl;
        suffix -= (int)vl;
    }
}
