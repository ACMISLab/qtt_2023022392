/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4506
 * Dataset record id: teacher::codenet_ae0baa2b11d3652e_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae0baa2b11d3652e_simple_seed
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
void relax_dp2_for_odd_m(const int *dp2_prev, int *dp2, int n, int m) {
    if (m <= 0 || (m & 1) == 0 || m >= n) {
        return;
    }
    for (int j = m; j < n; ++j) {
        int candidate = dp2_prev[j - m] + 1;
        if (dp2[j] > candidate) {
            dp2[j] = candidate;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_dp2_for_odd_m(const int *dp2_prev, int *dp2, int n, int m)
{
    if (m <= 0 || (m & 1) == 0 || m >= n) {
        return;
    }

    const int count = n - m;
    const int32_t *src = (const int32_t *)(dp2_prev);
    int32_t *dst = (int32_t *)(dp2 + m);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vprev = __riscv_vle32_v_i32m1(src + idx, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vcur = __riscv_vle32_v_i32m1(dst + idx, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
        __riscv_vse32_v_i32m1(dst + idx, vout, vl);
        idx += (int)vl;
    }
}
