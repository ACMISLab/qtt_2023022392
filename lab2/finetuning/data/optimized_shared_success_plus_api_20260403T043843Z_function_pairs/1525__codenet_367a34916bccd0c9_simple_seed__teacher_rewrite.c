/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1525
 * Dataset record id: teacher::codenet_367a34916bccd0c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_367a34916bccd0c9_simple_seed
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
int simple_seed(const int *restrict x, const int *restrict y, int s) {
    int maximum = 0;
    for (int i = 1; i < s; ++i) {
        int xi = x[i];
        int yi = y[i];
        for (int j = i; j < s; ++j) {
            int candidate = yi + y[j];
            int should_update = (xi + x[j] == s) && (candidate > maximum);
            maximum = should_update ? candidate : maximum;
        }
    }
    return maximum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict x, const int *restrict y, int s)
{
    const int32_t *x32 = (const int32_t *)x;
    const int32_t *y32 = (const int32_t *)y;

    int32_t maximum = 0;

    for (int i = 1; i < s; ++i) {
        int32_t xi = x32[i];
        int32_t yi = y32[i];
        int32_t target = (int32_t)s - xi;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(s - i));
        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int j = i; j < s; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s - j));

            vint32m1_t vx = __riscv_vle32_v_i32m1(x32 + j, vl);
            vint32m1_t vy = __riscv_vle32_v_i32m1(y32 + j, vl);

            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vx, target, vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vy, yi, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vcand_sel = __riscv_vmerge_vvm_i32m1(vzero, vcand, m, vl);
            vbest = __riscv_vmax_vv_i32m1(vbest, vcand_sel, vl);

            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(maximum, vlmax);
        vint32m1_t vmaxv = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
        __riscv_vse32_v_i32m1(&maximum, vmaxv, 1);
    }

    return (int)maximum;
}
