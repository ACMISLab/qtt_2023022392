/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4136
 * Dataset record id: teacher::codenet_9e9abee69fcdd7e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e9abee69fcdd7e0_simple_seed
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
void mktable(const int *n, int len, int *dp, int *dp2){
    for (int i = 0; i < len; ++i) {
        dp[i] = 1000100;
        dp2[i] = 1000100;
    }
    if (len > 0) {
        dp[0] = 0;
        dp2[0] = 0;
    }
    for (int i = 1; i < len; ++i) {
        int v = n[i];
        dp[i] = v < dp[i] ? v : dp[i];
        dp2[i] = v < dp2[i] ? v : dp2[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mktable(const int *n, int len, int *dp, int *dp2)
{
    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vfill = __riscv_vmv_v_x_i32m1(1000100, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + i), vfill, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + i), vfill, vl);
        i += (int)vl;
    }

    if (len > 0) {
        dp[0] = 0;
        dp2[0] = 0;
    }

    for (int i = 1; i < len;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
        vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)(n + i), vl);
        vint32m1_t vmin = __riscv_vmin_vx_i32m1(vn, 1000100, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + i), vmin, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + i), vmin, vl);
        i += (int)vl;
    }
}
