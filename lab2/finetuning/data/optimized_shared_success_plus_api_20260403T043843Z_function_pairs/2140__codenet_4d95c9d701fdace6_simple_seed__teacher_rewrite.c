/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2140
 * Dataset record id: teacher::codenet_4d95c9d701fdace6_simple_seed::grounded_direct_v1
 * sample_id: codenet_4d95c9d701fdace6_simple_seed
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
void Dfs(int i, int n, int m, const int *st, int *ans) {
    if (i > n) {
        int tot = 0;
        for (int j = 0; j < m; ++j) {
            int sum = 0;
            for (int k = 0; k < n; ++k) {
                sum += st[k * m + j];
            }
            tot += (sum > (n - sum)) ? sum : (n - sum);
        }
        if (tot > *ans) {
            *ans = tot;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Dfs(int i, int n, int m, const int *st, int *ans)
{
    if (i <= n) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - j));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

        for (int k = 0; k < n; ++k) {
            const int32_t *p = (const int32_t *)(st + k * m + j);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vn, vacc, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vacc, vother, vl);
        vtot = __riscv_vadd_vv_i32m1(vtot, vmax, vl);

        j += (int)vl;
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vtot, v_zero, vlmax);
    int tot = (int)__riscv_vmv_x_s_i32m1_i32(v_sum);

    if (tot > *ans) {
        *ans = tot;
    }
}
