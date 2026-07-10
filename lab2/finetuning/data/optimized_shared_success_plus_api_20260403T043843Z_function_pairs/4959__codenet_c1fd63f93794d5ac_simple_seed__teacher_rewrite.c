/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4959
 * Dataset record id: teacher::codenet_c1fd63f93794d5ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1fd63f93794d5ac_simple_seed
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
int simple_seed_score(const int *t, int R, int C, int S) {
    int curCnt = 0;
    for (int i = 0; i < C; ++i) {
        int rCnt = 0;
        int nrCnt = 0;
        for (int j = 0; j < R; ++j) {
            int v = ((S >> j) & 1) + t[j * C + i];
            if ((v + 1) % 2 == 0) {
                ++rCnt;
            }
            if (v % 2 == 0) {
                ++nrCnt;
            }
        }
        curCnt += (rCnt > nrCnt) ? rCnt : nrCnt;
    }
    return curCnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const int *t, int R, int C, int S)
{
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < C; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(C - i));
        vint32m1_t match = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < R; ++j) {
            int32_t bit = (int32_t)((S >> j) & 1);
            const int32_t *rowp = (const int32_t *)(t + (long long)j * (long long)C + i);

            vint32m1_t tv = __riscv_vle32_v_i32m1(rowp, vl);
            vint32m1_t parity = __riscv_vand_vx_i32m1(tv, 1, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(parity, bit, vl);

            vint32m1_t inc = __riscv_vmerge_vxm_i32m1(zeros, 1, m, vl);
            match = __riscv_vadd_vv_i32m1(match, inc, vl);
        }

        vint32m1_t neg_match = __riscv_vmul_vx_i32m1(match, -1, vl);
        vint32m1_t other = __riscv_vadd_vx_i32m1(neg_match, (int32_t)R, vl);

        int32_t half = (int32_t)(R >> 1);
        vbool32_t pick_match = __riscv_vmsgt_vx_i32m1_b32(match, half, vl);
        vint32m1_t maxv = __riscv_vmerge_vvm_i32m1(other, match, pick_match, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, maxv, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int32_t ans = 0;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&ans, vred, vl1);
    return (int)ans;
}
