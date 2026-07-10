/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0897
 * Dataset record id: teacher::codenet_195b75827da86d8c_simple_seed::grounded_direct_v1
 * sample_id: codenet_195b75827da86d8c_simple_seed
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
int boo(int n, int x, const int *bbb, int countb, int *yyy) {
    int mi = yyy[n] > 0 ? yyy[n] : 1000000;
    for (int i = 0; i < countb; ++i) {
        int v = bbb[i];
        if (v < n) {
            int cand = x + (n - v);
            if (cand < mi) {
                mi = cand;
            }
        }
    }
    yyy[n] = mi;
    return mi;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int boo(int n, int x, const int *bbb, int countb, int *yyy)
{
    int mi = yyy[n] > 0 ? yyy[n] : 1000000;

    if (countb > 0) {
        const int32_t base = (int32_t)x + (int32_t)n;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)countb);
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)mi, vlmax);
        const vint32m1_t vbase = __riscv_vmv_v_x_i32m1(base, vlmax);

        for (int i = 0; i < countb; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(countb - i));

            const vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(bbb + i), vl);
            const vbool32_t m = __riscv_vmslt_vx_i32m1_b32(vv, (int32_t)n, vl);

            const vint32m1_t vcand = __riscv_vsub_vv_i32m1(vbase, vv, vl);
            const vint32m1_t vcand_masked = __riscv_vmerge_vvm_i32m1(vbest, vcand, m, vl);
            vbest = __riscv_vmin_vv_i32m1(vbest, vcand_masked, vl);

            i += (int)vl;
        }

        const vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)mi, vlmax);
        const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
        int32_t best = 0;
        __riscv_vse32_v_i32m1(&best, vred, 1);
        mi = (int)best;
    }

    yyy[n] = mi;
    return mi;
}
