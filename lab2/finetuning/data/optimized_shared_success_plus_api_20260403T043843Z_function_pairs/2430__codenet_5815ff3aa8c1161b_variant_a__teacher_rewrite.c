/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2430
 * Dataset record id: teacher::codenet_5815ff3aa8c1161b_variant_a::grounded_direct_v1
 * sample_id: codenet_5815ff3aa8c1161b_variant_a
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
int stabilize_stride_segments(int *array, int n, int stride, int clamp) {
    if (array == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (clamp < 0) clamp = -clamp;

    int reduced = 0;
    for (int i = 0; i < n; i += stride) {
        int v = array[i];
        if (v > clamp) v = clamp;
        else if (v < -clamp) v = -clamp;
        array[i] = v;
        reduced += v;
    }

    for (int i = stride; i < n; i += stride) {
        int prev = array[i - stride];
        int cur = array[i];
        if (cur < prev) {
            int delta = (prev - cur) / 2;
            array[i - stride] = prev - delta;
            array[i] = cur + delta;
        } else if (clamp > 0 && cur - prev > clamp) {
            array[i] = prev + clamp;
        }
    }

    int checksum = 0;
    for (int i = 0; i < n; ++i) {
        checksum += array[i] * ((i % 3) + 1);
    }

    return reduced + checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stabilize_stride_segments(int *array, int n, int stride, int clamp)
{
    if (array == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (clamp < 0) clamp = -clamp;

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int neg_clamp = -clamp;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc_reduced = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        int *base = array + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        v = __riscv_vmax_vx_i32m1(v, neg_clamp, vl);
        v = __riscv_vmin_vx_i32m1(v, clamp, vl);

        __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);
        vacc_reduced = __riscv_vadd_vv_i32m1(vacc_reduced, v, vl);

        idx += (int)vl;
    }

    vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred_reduced =
        __riscv_vredsum_vs_i32m1_i32m1(vacc_reduced, vzero_i32, vlmax);
    int reduced = (int)__riscv_vmv_x_s_i32m1_i32(vred_reduced);

    for (int i = stride; i < n; i += stride) {
        int prev = array[i - stride];
        int cur = array[i];
        if (cur < prev) {
            int delta = (prev - cur) / 2;
            array[i - stride] = prev - delta;
            array[i] = cur + delta;
        } else if (clamp > 0 && cur - prev > clamp) {
            array[i] = prev + clamp;
        }
    }

    int checksum = 0;
    {
        const ptrdiff_t stride3 = (ptrdiff_t)(3 * (int)sizeof(int));

        // i % 3 == 0, weight = 1
        int i = 0;
        int remaining = (n + 2) / 3;
        if (remaining > 0) {
            size_t vlmax0 = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax0);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vlse32_v_i32m1(array + i, stride3, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                i += (int)(vl * 3);
                remaining -= (int)vl;
            }
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax0);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax0);
            checksum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        }
        // i % 3 == 1, weight = 2
        i = 1;
        remaining = (n + 1) / 3;
        if (remaining > 0) {
            size_t vlmax1 = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax1);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vlse32_v_i32m1(array + i, stride3, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                i += (int)(vl * 3);
                remaining -= (int)vl;
            }
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax1);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax1);
            checksum += (int)(2 * (int)__riscv_vmv_x_s_i32m1_i32(vred));
        }
        // i % 3 == 2, weight = 3
        i = 2;
        remaining = n / 3;
        if (remaining > 0) {
            size_t vlmax2 = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax2);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vlse32_v_i32m1(array + i, stride3, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                i += (int)(vl * 3);
                remaining -= (int)vl;
            }
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax2);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax2);
            checksum += (int)(3 * (int)__riscv_vmv_x_s_i32m1_i32(vred));
        }
    }

    return reduced + checksum;
}
