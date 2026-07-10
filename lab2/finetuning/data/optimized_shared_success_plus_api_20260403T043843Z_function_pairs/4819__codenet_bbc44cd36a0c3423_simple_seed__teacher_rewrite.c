/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4819
 * Dataset record id: teacher::codenet_bbc44cd36a0c3423_simple_seed::grounded_direct_v1
 * sample_id: codenet_bbc44cd36a0c3423_simple_seed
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
void init_dp(const int *num, int n, long long dp[21][n]) {
    for (int i = 0; i < 21; i++) {
        for (int j = 0; j < n; j++) {
            dp[i][j] = 0;
        }
    }
    dp[num[0]][0] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_dp(const int *num, int n, long long dp[21][n])
{
    int64_t *dp64 = (int64_t *)dp;
    size_t total = (size_t)21 * (size_t)n;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e64m8(total - idx);
        vint64m8_t v0 = __riscv_vmv_v_x_i64m8(0, vl);
        __riscv_vse64_v_i64m8(dp64 + idx, v0, vl);
        idx += vl;
    }
    dp[num[0]][0] = 1;
}
