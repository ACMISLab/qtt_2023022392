/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0711
 * Dataset record id: teacher::codenet_0acfc0c82860aca9_simple_seed::grounded_direct_v1
 * sample_id: codenet_0acfc0c82860aca9_simple_seed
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
void simple_seed_dp(const int *n, int len, int *dp, int *dp2) {
    for (int i = 0; i < len; ++i) {
        int is_first = (i == 0);
        int odd = n[i] & 1;
        dp[i] = is_first ? 0 : 1000100;
        dp2[i] = is_first ? 0 : (1000100 + odd);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_dp(const int *n, int len, int *dp, int *dp2)
{
    if (len <= 0) return;

    dp[0] = 0;
    dp2[0] = 0;

    for (int i = 1; i < len;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - i));

        vint32m8_t vbase = __riscv_vmv_v_x_i32m8(1000100, vl);
        __riscv_vse32_v_i32m8(dp + i, vbase, vl);

        vint32m8_t vn = __riscv_vle32_v_i32m8(n + i, vl);
        vint32m8_t vodd = __riscv_vand_vx_i32m8(vn, 1, vl);
        vint32m8_t vdp2 = __riscv_vadd_vv_i32m8(vbase, vodd, vl);
        __riscv_vse32_v_i32m8(dp2 + i, vdp2, vl);

        i += (int)vl;
    }
}
