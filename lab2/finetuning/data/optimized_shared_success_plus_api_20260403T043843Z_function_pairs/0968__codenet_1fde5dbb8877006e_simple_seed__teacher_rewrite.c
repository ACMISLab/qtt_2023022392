/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0968
 * Dataset record id: teacher::codenet_1fde5dbb8877006e_simple_seed::grounded_direct_v1
 * sample_id: codenet_1fde5dbb8877006e_simple_seed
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
void relax_coin_step(const int *dp1, int *dp2, int n, int m, int inf) {
    dp2[0] = 0;
    for (int j = 1; j <= n; ++j) {
        int keep = dp1[j];
        int take = (j >= m) ? (dp1[j - m] + 1) : inf;
        dp2[j] = (take < keep) ? take : keep;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_coin_step(const int *dp1, int *dp2, int n, int m, int inf)
{
    dp2[0] = 0;

    if (n <= 0) return;

    int j = 1;
    int start = m;
    if (start < 1) start = 1;

    while (j <= n && j < start) {
        int remaining = start - j;
        int avail = n - j + 1;
        if (remaining > avail) remaining = avail;

        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vkeep = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + j), vl);
        vint32m1_t vtake = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vkeep, vtake, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + j), vout, vl);
        j += (int)vl;
    }

    for (; j <= n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j + 1));

        vint32m1_t vkeep = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + j), vl);
        vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(dp1 + (j - m)), vl);
        vint32m1_t vtake = __riscv_vadd_vx_i32m1(vprev, 1, vl);

        vint32m1_t vout = __riscv_vmin_vv_i32m1(vkeep, vtake, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp2 + j), vout, vl);

        j += (int)vl;
    }
}
