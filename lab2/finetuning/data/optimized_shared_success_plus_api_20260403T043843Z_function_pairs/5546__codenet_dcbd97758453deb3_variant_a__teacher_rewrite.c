/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5546
 * Dataset record id: teacher::codenet_dcbd97758453deb3_variant_a::grounded_direct_v1
 * sample_id: codenet_dcbd97758453deb3_variant_a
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
int strided_activation_reduce(const int *x, int n, int *active, int *accum, int max_step)
{
    int i, j;
    int total = 0;

    if (n <= 0) {
        return 0;
    }
    if (max_step < 1) {
        max_step = 1;
    }

    for (i = 0; i < n; ++i) {
        active[i] = 1;
        accum[i] = 0;
    }

    for (i = 0; i < n; ++i) {
        if (active[i] && x[i] > 0) {
            int step = (x[i] % max_step) + 1;
            int delta = x[i] / step + 1;
            for (j = i + step; j < n; j += step) {
                accum[j] += delta;
                if (accum[j] > x[j]) {
                    active[j] = 0;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (active[i]) {
            total += accum[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_activation_reduce(const int *x, int n, int *active, int *accum, int max_step)
{
    int i;

    if (n <= 0) {
        return 0;
    }
    if (max_step < 1) {
        max_step = 1;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(active + i, vone, vl);
        __riscv_vse32_v_i32m1(accum + i, vzero, vl);
        i += (int)vl;
    }

    for (i = 0; i < n; ++i) {
        if (active[i] && x[i] > 0) {
            int step = (x[i] % max_step) + 1;
            int delta = x[i] / step + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

            for (int j = i + step; j < n; ) {
                int remaining = (n - j + step - 1) / step;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vx = __riscv_vlse32_v_i32m1(x + j, byte_stride, vl);
                vint32m1_t vacc = __riscv_vlse32_v_i32m1(accum + j, byte_stride, vl);
                vint32m1_t vupd = __riscv_vadd_vx_i32m1(vacc, delta, vl);
                __riscv_vsse32_v_i32m1(accum + j, byte_stride, vupd, vl);
                vbool32_t m_deact = __riscv_vmsgt_vv_i32m1_b32(vupd, vx, vl);
                vint32m1_t vact = __riscv_vlse32_v_i32m1(active + j, byte_stride, vl);
                vact = __riscv_vmerge_vxm_i32m1(vact, 0, m_deact, vl);
                __riscv_vsse32_v_i32m1(active + j, byte_stride, vact, vl);

                j += (int)vl * step;
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vact = __riscv_vle32_v_i32m1(active + i, vl);
        vint32m1_t vacc = __riscv_vle32_v_i32m1(accum + i, vl);
        vint32m1_t vmasked = __riscv_vmul_vv_i32m1(vacc, vact, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmasked, vl);
        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
