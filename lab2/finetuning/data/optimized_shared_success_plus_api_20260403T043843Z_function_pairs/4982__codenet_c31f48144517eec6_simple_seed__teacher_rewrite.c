/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4982
 * Dataset record id: teacher::codenet_c31f48144517eec6_simple_seed::grounded_direct_v1
 * sample_id: codenet_c31f48144517eec6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int cou(int a, int b, const int *x, int *dp) {
    int llo = 0;
    for (int i = 0; i < a * b; ++i) {
        dp[i] = x[i];
    }
    return llo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cou(int a, int b, const int *x, int *dp)
{
    int llo = 0;
    int n = a * b;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vx = __riscv_vle32_v_i32m8((const int32_t *)(x + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(dp + i), vx, vl);
        i += (int)vl;
    }

    return llo;
}
