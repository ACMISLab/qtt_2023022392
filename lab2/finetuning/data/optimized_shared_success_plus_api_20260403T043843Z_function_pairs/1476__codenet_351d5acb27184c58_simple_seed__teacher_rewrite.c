/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1476
 * Dataset record id: teacher::codenet_351d5acb27184c58_simple_seed::grounded_direct_v1
 * sample_id: codenet_351d5acb27184c58_simple_seed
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
int min_pair_abs_diff(const int *restrict table, int n) {
    int ans = 2000000;
    for (int i = 0; i < n - 1; ++i) {
        for (int k = i + 1; k < n; ++k) {
            int diff = table[i] - table[k];
            diff = diff < 0 ? -diff : diff;
            ans = diff < ans ? diff : ans;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_pair_abs_diff(const int *restrict table, int n)
{
    int ans = 2000000;
    if (n <= 1)
        return ans;

    const int32_t *tbl = (const int32_t *)table;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < n - 1; ++i) {
        int32_t ai = tbl[i];
        int k = i + 1;

        vint32m1_t vmin_acc = __riscv_vmv_v_x_i32m1(ans, vlmax);
        vint32m1_t vai = __riscv_vmv_v_x_i32m1(ai, vlmax);

        for (; k + (int)vlmax <= n; k += (int)vlmax) {
            vint32m1_t vb = __riscv_vle32_v_i32m1(tbl + k, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vai, vb, vlmax);

            vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vlmax);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vlmax);
            vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vneg, neg, vlmax);

            vmin_acc = __riscv_vmin_vv_i32m1(vmin_acc, vdiff, vlmax);
        }

        {
            vint32m1_t init = __riscv_vmv_v_x_i32m1(ans, vlmax);
            vint32m1_t red = __riscv_vredmin_vs_i32m1_i32m1(vmin_acc, init, vlmax);
            int vmin = __riscv_vmv_x_s_i32m1_i32(red);
            if (vmin < ans)
                ans = vmin;
        }

        for (; k < n; ++k) {
            int diff = (int)(ai - tbl[k]);
            diff = diff < 0 ? -diff : diff;
            if (diff < ans)
                ans = diff;
        }

        if (ans == 0)
            return 0;
    }

    return ans;
}
