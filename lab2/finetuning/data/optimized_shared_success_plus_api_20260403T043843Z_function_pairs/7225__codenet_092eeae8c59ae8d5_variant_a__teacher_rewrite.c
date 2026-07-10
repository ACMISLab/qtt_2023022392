/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7225
 * Dataset record id: teacher::codenet_092eeae8c59ae8d5_variant_a::grounded_direct_v1
 * sample_id: codenet_092eeae8c59ae8d5_variant_a
 * split: test
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int repair_strided_values_by_frequency(int *arr, int n, int stride,
                                       int min_val, int max_val,
                                       int *bins, int bins_len,
                                       int min_support)
{
    int i;
    int value_range;
    int mode_bin = 0;
    int mode_count = -1;
    int replaced = 0;

    if (!arr || !bins || n <= 0 || stride <= 0 || max_val < min_val) {
        return 0;
    }

    value_range = max_val - min_val + 1;
    if (bins_len < value_range) {
        return 0;
    }

    for (i = 0; i < value_range; i++) {
        bins[i] = 0;
    }

    for (i = 0; i < n; i++) {
        int v = arr[i * stride];
        if (v >= min_val && v <= max_val) {
            bins[v - min_val]++;
        }
    }

    for (i = 0; i < value_range; i++) {
        if (bins[i] > mode_count) {
            mode_count = bins[i];
            mode_bin = i;
        }
    }

    if (mode_count <= 0) {
        return 0;
    }

    for (i = 0; i < n; i++) {
        int idx = i * stride;
        int v = arr[idx];

        if (v < min_val || v > max_val) {
            arr[idx] = mode_bin + min_val;
            replaced++;
        } else if (bins[v - min_val] < min_support) {
            arr[idx] = mode_bin + min_val;
            replaced++;
        }
    }

    return replaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int repair_strided_values_by_frequency(int *arr, int n, int stride, int min_val,
                                      int max_val, int *bins, int bins_len,
                                      int min_support) {
    int mode_bin = 0;
    int mode_count = -1;
    int replaced = 0;

    if (!arr || !bins || n <= 0 || stride <= 0 || max_val < min_val) {
        return 0;
    }

    int value_range = max_val - min_val + 1;
    if (bins_len < value_range) {
        return 0;
    }

    // Zero bins.
    for (int i = 0; i < value_range;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(value_range - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(bins + i), vzero, vl);
        i += (int)vl;
    }

    // Build histogram (scatter increments => keep scalar).
    for (int i = 0; i < n; ++i) {
        int v = arr[i * stride];
        if (v >= min_val && v <= max_val) {
            bins[v - min_val]++;
        }
    }

    // Find mode.
    for (int i = 0; i < value_range; ++i) {
        int c = bins[i];
        if (c > mode_count) {
            mode_count = c;
            mode_bin = i;
        }
    }

    if (mode_count <= 0) {
        return 0;
    }

    int replacement = mode_bin + min_val;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    // Replace out-of-range or low-support values using vector compares + gather.
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, min_val, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, max_val, vl);
        vbool32_t m_out = __riscv_vmor_mm_b32(m_lt, m_gt, vl);
        vbool32_t m_in = __riscv_vmnot_m_b32(m_out, vl);

        // Gather bin counts for in-range lanes.
        vint32m1_t vidx = __riscv_vsub_vx_i32m1(v, min_val, vl);
        vuint32m1_t voff =
            __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), 2, vl);
        vint32m1_t vcnt = __riscv_vluxei32_v_i32m1_m(m_in, (const int32_t *)bins, voff, vl);

        vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(vcnt, min_support, vl);
        vbool32_t m_in_low = __riscv_vmand_mm_b32(m_in, m_low, vl);
        vbool32_t m_rep = __riscv_vmor_mm_b32(m_out, m_in_low, vl);

        replaced += (int)__riscv_vcpop_m_b32(m_rep, vl);

        vint32m1_t vrepl = __riscv_vmv_v_x_i32m1(replacement, vl);
        __riscv_vsse32_v_i32m1_m(m_rep, (int32_t *)base, byte_stride, vrepl, vl);

        i += (int)vl;
    }

    return replaced;
}
