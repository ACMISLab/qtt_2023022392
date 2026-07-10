/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6029
 * Dataset record id: teacher::codenet_32f09cebd4d4c41c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_32f09cebd4d4c41c_simple_seed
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
void check(int *dp, int n) {
    for (int i = 0; i < n; ++i) {
        int v = dp[i];
        dp[i] = v + (v == 1);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void check(int *dp, int n)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(dp + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 1, vl);
        v = __riscv_vadd_vx_i32m1_m(m, v, 1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + i), v, vl);
        i += (int)vl;
    }
}
