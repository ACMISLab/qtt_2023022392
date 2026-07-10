/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3547
 * Dataset record id: teacher::codenet_87fb40990c5fe373_simple_seed::grounded_direct_v1
 * sample_id: codenet_87fb40990c5fe373_simple_seed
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
int compute_tot(const int *st, int n, int m) {
    int tot = 0;
    for (int j = 1; j <= m; ++j) {
        int sum = 0;
        for (int k = 1; k <= n; ++k) {
            sum += st[k * (m + 1) + j];
        }
        tot += (sum > (n - sum)) ? sum : (n - sum);
    }
    return tot;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_tot(const int *st, int n, int m)
{
    if (n <= 0 || m <= 0) {
        return 0;
    }

    const size_t stride = (size_t)m + 1u;
    int tot = 0;

    for (int j = 1; j <= m;) {
        const size_t rem = (size_t)(m - j + 1);
        const size_t vl = __riscv_vsetvl_e32m1(rem);

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        const int32_t *base = (const int32_t *)(st + j);
        for (int k = 1; k <= n; ++k) {
            const int32_t *p = base + (ptrdiff_t)k * (ptrdiff_t)stride;
            const vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        const vint32m1_t vns = __riscv_vrsub_vx_i32m1(vsum, n, vl);
        const vint32m1_t vbest = __riscv_vmax_vv_i32m1(vsum, vns, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vbest, vzero, vl);
        tot += (int)__riscv_vmv_x_s_i32m1_i32(vred);

        j += (int)vl;
    }

    return tot;
}
