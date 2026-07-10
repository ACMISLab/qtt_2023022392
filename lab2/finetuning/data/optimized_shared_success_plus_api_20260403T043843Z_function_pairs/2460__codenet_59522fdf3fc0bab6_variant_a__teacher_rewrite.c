/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2460
 * Dataset record id: teacher::codenet_59522fdf3fc0bab6_variant_a::grounded_direct_v1
 * sample_id: codenet_59522fdf3fc0bab6_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int attenuate_multiples_and_sum(const int *weights, int n, int *values) {
    int total = 0;
    if (n <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (values[i] <= 0) {
            int step = i + 1;
            int delta = weights[i] >= 0 ? weights[i] : -weights[i];
            for (int j = i + step; j < n; j += step) {
                if (values[j] > delta) {
                    values[j] -= delta;
                } else {
                    values[j] = 0;
                }
            }
        }
    }

    for (int k = 0; k < n; ++k) {
        total += values[k];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int attenuate_multiples_and_sum(const int *weights, int n, int *values)
{
    if (n <= 0) {
        return 0;
    }

    for (int i = 1; i < n; ++i) {
        if (values[i] <= 0) {
            int step = i + 1;
            int delta = (weights[i] >= 0) ? weights[i] : -weights[i];
            int j = i + step;
            ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(values[0]);
            while (j < n) {
                int remaining = (n - j + step - 1) / step;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vcur = __riscv_vlse32_v_i32m1((const int32_t *)(values + j), stride, vl);
                vint32m1_t vdec = __riscv_vsub_vx_i32m1(vcur, delta, vl);
                vint32m1_t vout = __riscv_vmax_vx_i32m1(vdec, 0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(values + j), stride, vout, vl);

                j += (int)vl * step;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(values + k), vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, vv, vl);
        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total = 0;
    __riscv_vse32_v_i32m1((int32_t *)&total, vred, 1);
    return total;
}
