/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0773
 * Dataset record id: teacher::codenet_0f6361a22925d128_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f6361a22925d128_simple_seed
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
int fill_dp_simple(int i, int cnt, int dp[][11][21]) {
    for (int j = 10; j > 0; --j) {
        int k_limit = 20 - ((i % 3 != 0 && j % 2 == 0) ? 1 : 0);
        for (int k = k_limit; k > 0; --k) {
            dp[i][j][k] = cnt++;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_dp_simple(int i, int cnt, int dp[][11][21])
{
    for (int j = 10; j > 0; --j) {
        int k_limit = 20 - ((i % 3 != 0 && (j % 2) == 0) ? 1 : 0);
        int k = k_limit;
        while (k > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)k);
            int start_k = k - (int)vl + 1;

            vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
            vuint32m1_t neg_idx =
                __riscv_vmul_vx_u32m1(vidx, 0xFFFFFFFFu, vl);

            uint32_t base_plus = (uint32_t)(cnt + (int)vl - 1);
            vuint32m1_t vbase = __riscv_vmv_v_x_u32m1(base_plus, vl);
            vuint32m1_t vout = __riscv_vadd_vv_u32m1(vbase, neg_idx, vl);

            __riscv_vse32_v_u32m1((uint32_t *)&dp[i][j][start_k], vout, vl);

            cnt += (int)vl;
            k -= (int)vl;
        }
    }
    return cnt;
}
