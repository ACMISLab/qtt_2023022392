/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3225
 * Dataset record id: teacher::codenet_7a576b9afe5623a4_variant_a::grounded_direct_v1
 * sample_id: codenet_7a576b9afe5623a4_variant_a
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
int prune_and_weight_sum(const int *values, int n, int stride, int limit, int *keep) {
    int i, j;
    int total = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (i = 0; i < n; ++i) {
        if (values[i] <= limit) {
            keep[i] = 0;
            for (j = i + stride; j < n; j += stride) {
                if (values[j] <= values[i]) {
                    keep[j] = 0;
                }
            }
        }
    }

    for (i = 0; i < n; i += stride) {
        if (keep[i]) {
            total += values[i];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_and_weight_sum(const int *values, int n, int stride, int limit, int *keep)
{
    int i;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(keep + i), ones, vl);
        i += (int)vl;
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        for (i = 0; i < n; ++i) {
            int vi = values[i];
            if (vi <= limit) {
                keep[i] = 0;

                int start = i + stride;
                if (start < n) {
                    int count = (n - start + stride - 1) / stride;
                    int k = 0;

                    while (k < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
                        const int32_t *vbase = (const int32_t *)(values + start + k * stride);
                        int32_t *kbase = (int32_t *)(keep + start + k * stride);

                        vint32m1_t vvals = __riscv_vlse32_v_i32m1(vbase, byte_stride, vl);
                        vint32m1_t vkeep = __riscv_vlse32_v_i32m1((const int32_t *)kbase, byte_stride, vl);
                        vbool32_t le_mask = __riscv_vmsle_vx_i32m1_b32(vvals, vi, vl);
                        vint32m1_t merged = __riscv_vmerge_vxm_i32m1(vkeep, 0, le_mask, vl);

                        __riscv_vsse32_v_i32m1(kbase, byte_stride, merged, vl);
                        k += (int)vl;
                    }
                }
            }
        }
    }

    int count = (n + stride - 1) / stride;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = values + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int *kbase = keep + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t vvals = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
        vint32m1_t vkeep = __riscv_vlse32_v_i32m1((const int32_t *)kbase, byte_stride, vl);
        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vvals, vkeep, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vprod, vl);
        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
