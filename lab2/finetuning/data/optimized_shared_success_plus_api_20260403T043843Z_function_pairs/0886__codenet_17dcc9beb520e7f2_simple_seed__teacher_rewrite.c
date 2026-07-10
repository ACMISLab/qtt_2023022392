/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0886
 * Dataset record id: teacher::codenet_17dcc9beb520e7f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_17dcc9beb520e7f2_simple_seed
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
int solve2(int n, const int *p, int *memo2) {
    int ans = 2147483647;
    for (int i = 180; i > 0; --i) {
        int pi = p[i];
        if ((pi & 1) != 0 && n >= pi && pi < ans) {
            ans = pi;
        }
    }
    memo2[n] = ans;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve2(int n, const int *p, int *memo2)
{
    const int32_t inf = 2147483647;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)180);
    vint32m1_t vminv = __riscv_vmv_v_x_i32m1(inf, vlmax);
    const vint32m1_t vinfv = vminv;

    for (int i = 1; i <= 180; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(181 - i));
        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);

        vint32m1_t vodd = __riscv_vand_vx_i32m1(vp, 1, vl);
        vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vp, n, vl);
        vbool32_t mcond = __riscv_vmand_mm_b32(modd, mle, vl);

        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vinfv, vp, mcond, vl);
        vminv = __riscv_vmin_vv_i32m1_tu(vminv, vminv, vcand, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vminv, vinfv, vlmax);

    int32_t tmp;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&tmp, vred, vl1);
    int ans = (int)tmp;

    memo2[n] = ans;
    return ans;
}
