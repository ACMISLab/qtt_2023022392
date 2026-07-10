/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1685
 * Dataset record id: teacher::codenet_3bfdcab3a867f5d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_3bfdcab3a867f5d9_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void update_dp_simple(int N, const int array[], int dp[][21]) {
    if (N <= 0) return;
    dp[0][array[0]] = 1;
    for (int i = 1; i < N; i++) {
        int k = array[i];
        for (int j = 0; j + k <= 20; j++) {
            dp[i][j + k] += dp[i - 1][j];
        }
        for (int j = 20; j - k >= 0; j--) {
            dp[i][j - k] += dp[i - 1][j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp_simple(int N, const int array[], int dp[][21])
{
    if (N <= 0) return;

    dp[0][array[0]] = 1;

    for (int i = 1; i < N; i++) {
        int k = array[i];
        int len = 21 - k;
        int *dpi = dp[i];
        const int *dpp = dp[i - 1];

        for (int off = 0; off < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dpi + k + off), vl);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(dpp + off), vl);
            vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dpi + k + off), vdst, vl);
            off += (int)vl;
        }

        for (int off = 0; off < len; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dpi + off), vl);
            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(dpp + k + off), vl);
            vdst = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dpi + off), vdst, vl);
            off += (int)vl;
        }
    }
}
