/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3369
 * Dataset record id: teacher::codenet_8045b94c68b850d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_8045b94c68b850d0_simple_seed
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
void update_dp1_simple(int *dp1, const int *prev, int n) {
    dp1[0] = 0;
    for (int i = 1; i <= n; ++i) {
        int candidate = prev[i] + 1;
        if (dp1[i] > candidate) {
            dp1[i] = candidate;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_dp1_simple(int *dp1, const int *prev, int n)
{
    dp1[0] = 0;
    if (n <= 0) {
        return;
    }

    int i = 1;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vint32m1_t vdp = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + i), vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + i), vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vdp, vcand, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp1 + i), vout, vl);
        i += (int)vl;
    }
}
