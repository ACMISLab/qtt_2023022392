/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0282
 * Dataset record id: chosen::codenet_386312409b6af987_variant_a
 * sample_id: codenet_386312409b6af987_variant_a
 * split: train
 * source: selected_pair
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
int update_and_reduce_strided(int *x, const int *upper, int n, int stride, int reset_mode) {
    int total = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int *xp = x + idx;
        int value = *xp;

        if (reset_mode) {
            if (value < 0) {
                *xp = 0;
                continue;
            }
            if (value > upper[i]) {
                *xp = upper[i];
            }
        } else {
            int delta = upper[i] - value;
            if (delta < 0) {
                *xp = upper[i];
            } else {
                *xp = value + delta / 2;
            }
        }

        total += *xp;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_and_reduce_strided(int *x, const int *upper, int n, int stride, int reset_mode)
{
    int total = 0;
    if (stride == 0) {
        for (int i = 0; i < n; ++i) {
            int value = x[0];
            int cap = upper[i];

            if (reset_mode) {
                if (value < 0) {
                    x[0] = 0;
                    continue;
                }
                if (value > cap) {
                    x[0] = cap;
                }
            } else {
                int delta = cap - value;
                if (delta < 0) {
                    x[0] = cap;
                } else {
                    x[0] = value + delta / 2;
                }
            }

            total += x[0];
        }
        return total;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int *base = x + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vupper = __riscv_vle32_v_i32m1(upper + i, vl);

        vint32m1_t vres;
        if (reset_mode) {
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vx, vupper, vl);
            vbool32_t mask_neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vres = __riscv_vmerge_vxm_i32m1(vmin, 0, mask_neg, vl);
        } else {
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vupper, vx, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdelta, 1, vl);
            vint32m1_t vtmp = __riscv_vadd_vv_i32m1(vx, vhalf, vl);
            vbool32_t mask_delta_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vres = __riscv_vmerge_vvm_i32m1(vtmp, vupper, mask_delta_neg, vl);
        }

        __riscv_vsse32_v_i32m1(base, byte_stride, vres, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vres, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vsum);
        i += (int)vl;
    }
    return total;
}
