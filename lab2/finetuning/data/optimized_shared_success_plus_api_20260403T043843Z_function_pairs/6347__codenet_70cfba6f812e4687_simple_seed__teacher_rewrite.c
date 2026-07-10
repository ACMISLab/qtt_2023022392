/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6347
 * Dataset record id: teacher::codenet_70cfba6f812e4687_simple_seed::skeleton_first_v1
 * sample_id: codenet_70cfba6f812e4687_simple_seed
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
void flip_column_if_majority_one(int a, int m, int dp[a][m], int e) {
    int ddf = 0;
    for (int g = 0; g < a; g++) {
        if (dp[g][e] == 1) {
            ddf++;
        }
    }
    if (ddf > a / 2) {
        for (int g = 0; g < a; g++) {
            if (dp[g][e] == 0) {
                dp[g][e] = 1;
            } else if (dp[g][e] == 1) {
                dp[g][e] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void flip_column_if_majority_one(int a, int m, int dp[a][m], int e) {
    int ddf = 0;
    const ptrdiff_t stride = (ptrdiff_t)m * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)a);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *rbase = (const int32_t *)&dp[0][e];
    int g = 0;
    while (g < a) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(a - g));
        vint32m1_t col = __riscv_vlse32_v_i32m1(rbase, stride, vl);
        vbool32_t is1 = __riscv_vmseq_vx_i32m1_b32(col, 1, vl);
        vint32m1_t inc =
            __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, is1, vl);
        acc = __riscv_vadd_vv_i32m1(acc, inc, vl);

        rbase += (ptrdiff_t)vl * (ptrdiff_t)m;
        g += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t red =
        __riscv_vredsum_vs_i32m1_i32m1(acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int32_t red0 = 0;
    __riscv_vse32_v_i32m1(&red0, red, __riscv_vsetvl_e32m1(1));
    ddf = (int)red0;

    if (ddf > a / 2) {
        int32_t *wbase = (int32_t *)&dp[0][e];
        g = 0;
        while (g < a) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(a - g));
            vint32m1_t col = __riscv_vlse32_v_i32m1(wbase, stride, vl);

            vbool32_t is0 = __riscv_vmseq_vx_i32m1_b32(col, 0, vl);
            vbool32_t is1 = __riscv_vmseq_vx_i32m1_b32(col, 1, vl);

            vint32m1_t flipped = __riscv_vmerge_vxm_i32m1(col, 1, is0, vl);
            flipped = __riscv_vmerge_vxm_i32m1(flipped, 0, is1, vl);

            __riscv_vsse32_v_i32m1(wbase, stride, flipped, vl);

            wbase += (ptrdiff_t)vl * (ptrdiff_t)m;
            g += (int)vl;
        }
    }
}
