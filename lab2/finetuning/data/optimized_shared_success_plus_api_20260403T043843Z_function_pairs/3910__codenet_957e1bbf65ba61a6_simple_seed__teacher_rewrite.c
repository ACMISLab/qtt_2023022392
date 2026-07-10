/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3910
 * Dataset record id: teacher::codenet_957e1bbf65ba61a6_simple_seed::grounded_direct_v1
 * sample_id: codenet_957e1bbf65ba61a6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
void update_dp_grid(int *dp, int a, int b) {
    if (a <= 0 || b <= 0) return;
    dp[0] = 1;
    for (int k = 0; k < a * b; ++k) {
        int i = k / b;
        int j = k % b;
        if (dp[k] < 0) continue;
        if (i > 0 && dp[k - b] >= 0) dp[k] += dp[k - b];
        if (j > 0 && dp[k - 1] >= 0) dp[k] += dp[k - 1];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp_grid(int *dp, int a, int b)
{
    if (a <= 0 || b <= 0) {
        return;
    }

    dp[0] = 1;

    for (int i = 0; i < a; ++i) {
        int idx = i * b;

        if (i > 0) {
            for (int j = 0; j < b; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(b - j));

                vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(dp + idx + j), vl);
                vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(dp + idx + j - b), vl);

                vbool32_t mcur = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vcur, 0, vl), vl);
                vbool32_t mtop = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vtop, 0, vl), vl);
                vbool32_t m = __riscv_vmand_mm_b32(mcur, mtop, vl);

                vcur = __riscv_vadd_vv_i32m1_m(m, vcur, vtop, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dp + idx + j), vcur, vl);

                j += (int)vl;
            }
        }

        for (int j = 1; j < b; ++j) {
            int k = idx + j;
            int cur = dp[k];
            if (cur < 0) {
                continue;
            }
            int left = dp[k - 1];
            if (left >= 0) {
                dp[k] = cur + left;
            }
        }
    }
}
