/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0975
 * Dataset record id: teacher::codenet_20728bc6878ac0d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_20728bc6878ac0d3_simple_seed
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
void solve1(const int *pol, int *dp1, int n) {
    for (int i = 0; i < n; ++i) {
        int v = pol[i] + 1;
        dp1[i] = v < n ? v : n;
    }
    if (n > 0) {
        dp1[0] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve1(const int *pol, int *dp1, int n)
{
    if (n <= 0) return;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vpol = __riscv_vle32_v_i32m8((const int32_t *)(pol + i), vl);
        vint32m8_t v = __riscv_vadd_vx_i32m8(vpol, 1, vl);
        vint32m8_t vclamp = __riscv_vmin_vx_i32m8(v, n, vl);
        __riscv_vse32_v_i32m8((int32_t *)(dp1 + i), vclamp, vl);
        i += (int)vl;
    }

    dp1[0] = 0;
}
