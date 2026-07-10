/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6208
 * Dataset record id: teacher::codenet_aabc3a64a199fbcd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_aabc3a64a199fbcd_simple_seed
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
int maxium_pair_sum(const int *restrict x, const int *restrict y, int s)
{
    int maxium = 0;
    for (int i = 1; i < s; ++i) {
        for (int j = i; j < s; ++j) {
            int sum_x = x[i] + x[j];
            int candidate = (sum_x == s) ? (y[i] + y[j]) : maxium;
            maxium = (candidate > maxium) ? candidate : maxium;
        }
    }
    return maxium;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maxium_pair_sum(const int *restrict x, const int *restrict y, int s)
{
    int maxium = 0;
    if (s <= 1) return 0;

    const int32_t *x32 = (const int32_t *)(const void *)x;
    const int32_t *y32 = (const int32_t *)(const void *)y;

    for (int i = 1; i < s; ++i) {
        int32_t xi = x32[i];
        int32_t yi = y32[i];

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(s - i));
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1((int32_t)maxium, vlmax);

        int j = i;
        while (j < s) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s - j));

            vint32m1_t vx = __riscv_vle32_v_i32m1(x32 + j, vl);
            vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + j, vl);

            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vx, xi, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vy, yi, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vsum, (int32_t)s, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero, vcand, m, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, vsel, vl);

            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)maxium, vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
        int32_t best_i = (int32_t)maxium;
        __riscv_vse32_v_i32m1(&best_i, vred, 1);
        maxium = (int)best_i;
    }

    return maxium;
}
