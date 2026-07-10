/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3462
 * Dataset record id: teacher::codenet_8372a61fdbaf2553_variant_a::grounded_direct_v1
 * sample_id: codenet_8372a61fdbaf2553_variant_a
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
int build_strided_histogram_prefix(const int *values, int n, int stride, int low, int high, int *hist_prefix) {
    if (values == 0 || hist_prefix == 0 || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int bins = high - low + 1;
    for (int b = 0; b < bins; ++b) {
        hist_prefix[b] = 0;
    }

    int in_range = 0;
    for (int i = 0; i < n; i += stride) {
        int v = *(values + i);
        if (v >= low && v <= high) {
            int *cell = hist_prefix + (v - low);
            *cell = *cell + 1;
            in_range += 1;
        }
    }

    for (int b = 1; b < bins; ++b) {
        hist_prefix[b] += hist_prefix[b - 1];
    }

    return in_range;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_histogram_prefix(const int *values, int n, int stride, int low, int high, int *hist_prefix)
{
    if (values == 0 || hist_prefix == 0 || n <= 0 || stride <= 0 || low > high) {
        return 0;
    }

    int bins = high - low + 1;
    for (int b = 0; b < bins; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(bins - b));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hist_prefix + b), vz, vl);
        b += (int)vl;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int in_range = 0;

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const int *base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, low, vl);
        vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vv, high, vl);
        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge, m_le, vl);

        in_range += (int)__riscv_vcpop_m_b32(m_in, vl);

        vint32m1_t vidx = __riscv_vsub_vx_i32m1(vv, low, vl);
        vbool32_t m_rem = m_in;
        while (__riscv_vcpop_m_b32(m_rem, vl) != 0) {
            size_t first = (size_t)__riscv_vfirst_m_b32(m_rem, vl);
            vint32m1_t v_first = __riscv_vslidedown_vx_i32m1(vidx, first, vl);
            int idx0 = __riscv_vmv_x_s_i32m1_i32(v_first);

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vidx, idx0, vl);
            vbool32_t m_same = __riscv_vmand_mm_b32(m_rem, m_eq, vl);
            hist_prefix[idx0] += (int)__riscv_vcpop_m_b32(m_same, vl);

            m_rem = __riscv_vmand_mm_b32(m_rem, __riscv_vmnot_m_b32(m_same, vl), vl);
        }

        i += (int)vl;
    }

    for (int b = 1; b < bins; ++b) {
        hist_prefix[b] += hist_prefix[b - 1];
    }

    return in_range;
}
