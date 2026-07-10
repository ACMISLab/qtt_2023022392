/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6260
 * Dataset record id: teacher::codenet_cfd84674abb4f0b2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cfd84674abb4f0b2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int compute_column_majority_sum(int n, int m, const int map[n + 1][m + 1]) {
    int ans = 0;
    for (int i = 1; i <= m; i++) {
        int sum1 = 0, sum2 = 0;
        for (int j = 1; j <= n; j++) {
            if (map[j][i])
                sum1++;
            else
                sum2++;
        }
        ans += (sum1 > sum2) ? sum1 : sum2;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_column_majority_sum(int n, int m, const int map[n + 1][m + 1])
{
    if (n <= 0 || m <= 0) return 0;

    int32_t counts[m + 1];
    for (int i = 1; i <= m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i + 1));
        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)&counts[i], v0, vl);
        i += (int)vl;
    }

    for (int j = 1; j <= n; j++) {
        for (int i = 1; i <= m; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i + 1));
            vint32m1_t vmap = __riscv_vle32_v_i32m1((const int32_t *)&map[j][i], vl);
            vbool32_t m_nonzero = __riscv_vmsne_vx_i32m1_b32(vmap, 0, vl);

            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vinc = __riscv_vmerge_vvm_i32m1(v0, v1, m_nonzero, vl);
            vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)&counts[i], vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vinc, vl);
            __riscv_vse32_v_i32m1((int32_t *)&counts[i], vcnt, vl);

            i += (int)vl;
        }
    }

    size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)m);
    size_t vlmax64 = __riscv_vsetvl_e64m2(vlmax32);
    vint64m2_t v_sum = __riscv_vmv_v_x_i64m2(0, vlmax64);

    for (int i = 1; i <= m; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i + 1));
        vint32m1_t vcnt = __riscv_vle32_v_i32m1((const int32_t *)&counts[i], vl);
        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vother = __riscv_vsub_vv_i32m1(vn, vcnt, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vmax, vl);
        v_sum = __riscv_vadd_vv_i64m2(v_sum, v64, vl);
        i += (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(v_sum, v0, vlmax64);
    int64_t sum_lane = 0;
    __riscv_vse64_v_i64m1(&sum_lane, v_red, 1);
    return (int)sum_lane;
}
