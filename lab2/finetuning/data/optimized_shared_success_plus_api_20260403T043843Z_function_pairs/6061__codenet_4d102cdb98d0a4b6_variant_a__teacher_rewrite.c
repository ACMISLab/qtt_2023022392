/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6061
 * Dataset record id: teacher::codenet_4d102cdb98d0a4b6_variant_a::whitelist_strict_v1
 * sample_id: codenet_4d102cdb98d0a4b6_variant_a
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
int process_strided_candidates(const int *values, int n, int stride, int cutoff, int *flags, int *prefix_counts) {
    if (values == 0 || flags == 0 || prefix_counts == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    flags[0] = 0;
    if (n > 1) {
        flags[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        flags[i] = (values[i * stride] >= cutoff) ? 1 : 0;
    }

    for (int i = 2; i < n; ++i) {
        if (!flags[i]) {
            continue;
        }
        int pivot = values[i * stride];
        for (int j = i + i; j < n; j += i) {
            if (values[j * stride] <= pivot) {
                flags[j] = 0;
            }
        }
    }

    prefix_counts[0] = flags[0];
    for (int i = 1; i < n; ++i) {
        prefix_counts[i] = prefix_counts[i - 1] + flags[i];
    }

    int reduced_sum = 0;
    for (int i = 0; i < n; ++i) {
        if (flags[i] && ((i & 1) == 0)) {
            reduced_sum += values[i * stride];
        }
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_strided_candidates(const int *values, int n, int stride, int cutoff, int *flags, int *prefix_counts) {
    if (values == 0 || flags == 0 || prefix_counts == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    flags[0] = 0;
    if (n > 1) {
        flags[1] = 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int i = 2;

    if (cutoff == (-2147483647 - 1)) {
        for (; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(flags + i, ones, vl);
            i += (int)vl;
        }
    } else {
        int cmp_base = cutoff - 1;
        for (; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vv = __riscv_vlse32_v_i32m1(values + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(vv, cmp_base, vl);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t out = __riscv_vmerge_vxm_i32m1(zeros, 1, ge_mask, vl);
            __riscv_vse32_v_i32m1(flags + i, out, vl);
            i += (int)vl;
        }
    }

    for (i = 2; i < n; ++i) {
        if (!flags[i]) {
            continue;
        }
        int pivot = values[i * stride];
        for (int j = i + i; j < n; j += i) {
            if (values[j * stride] <= pivot) {
                flags[j] = 0;
            }
        }
    }

    prefix_counts[0] = flags[0];
    for (i = 1; i < n; ++i) {
        prefix_counts[i] = prefix_counts[i - 1] + flags[i];
    }

    int reduced_sum = 0;
    {
        int even_count = (n + 1) >> 1;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        const ptrdiff_t flag_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        const ptrdiff_t val_stride = byte_stride * 2;

        int k = 0;
        for (; k + (int)vlmax <= even_count; k += (int)vlmax) {
            vint32m1_t vflag = __riscv_vlse32_v_i32m1(flags + (k * 2), flag_stride, vlmax);
            vbool32_t mflag = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vlmax);

            const int *val_ptr = values + (ptrdiff_t)(k * 2) * (ptrdiff_t)stride;
            vint32m1_t vval = __riscv_vlse32_v_i32m1(val_ptr, val_stride, vlmax);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t m01 = __riscv_vmerge_vxm_i32m1(vzero, 1, mflag, vlmax);
            vint32m1_t vmasked = __riscv_vmul_vv_i32m1(vval, m01, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmasked, vlmax);
        }

        int tail_sum = 0;
        for (; k < even_count; ++k) {
            int idx = k * 2;
            if (flags[idx]) {
                tail_sum += values[idx * stride];
            }
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, vred, (size_t)1);
        reduced_sum = (int)tmp + tail_sum;
    }

    return reduced_sum;
}
