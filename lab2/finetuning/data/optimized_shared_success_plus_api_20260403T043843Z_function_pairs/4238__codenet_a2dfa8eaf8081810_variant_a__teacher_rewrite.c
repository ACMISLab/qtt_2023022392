/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4238
 * Dataset record id: teacher::codenet_a2dfa8eaf8081810_variant_a::grounded_direct_v1
 * sample_id: codenet_a2dfa8eaf8081810_variant_a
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
long long fuse_reverse_merge_stride_reduce(const int *src, int *scratch, int *dst, int left, int mid, int right, int stride, int gate) {
    if (src == 0 || scratch == 0 || dst == 0) return 0;
    if (left < 0 || left > mid || mid >= right || stride <= 0) return 0;

    int left_count = mid - left + 1;
    int right_count = right - mid;
    int total = right - left + 1;

    for (int p = 0; p < left_count; ++p) {
        scratch[p] = src[left + p];
    }
    for (int p = 0; p < right_count; ++p) {
        scratch[left_count + p] = src[right - p];
    }

    int i = 0;
    int j = total - 1;
    for (int k = left; k <= right; ++k) {
        if (scratch[i] <= scratch[j]) {
            dst[k] = scratch[i];
            ++i;
        } else {
            dst[k] = scratch[j];
            --j;
        }
    }

    long long reduced = 0;
    for (int k = left; k <= right; k += stride) {
        int v = dst[k];
        if (v >= gate) {
            reduced += (long long)v;
        } else if ((k - left) % (2 * stride) == 0) {
            reduced -= (long long)(gate - v);
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long fuse_reverse_merge_stride_reduce(const int *src, int *scratch, int *dst, int left, int mid, int right, int stride, int gate)
{
    if (src == 0 || scratch == 0 || dst == 0) return 0;
    if (left < 0 || left > mid || mid >= right || stride <= 0) return 0;

    int left_count = mid - left + 1;
    int right_count = right - mid;
    int total = right - left + 1;

    int p = 0;
    while (p < left_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(left_count - p));
        vint32m1_t v = __riscv_vle32_v_i32m1(src + left + p, vl);
        v = __riscv_vadd_vx_i32m1(v, 0, vl);
        __riscv_vse32_v_i32m1(scratch + p, v, vl);
        p += (int)vl;
    }

    p = 0;
    {
        ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
        while (p < right_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right_count - p));
            vint32m1_t v = __riscv_vlse32_v_i32m1(src + right - p, neg_stride, vl);
            v = __riscv_vadd_vx_i32m1(v, 0, vl);
            __riscv_vse32_v_i32m1(scratch + left_count + p, v, vl);
            p += (int)vl;
        }
    }

    int i = 0;
    int j = total - 1;
    for (int k = left; k <= right; ++k) {
        if (scratch[i] <= scratch[j]) {
            dst[k] = scratch[i];
            ++i;
        } else {
            dst[k] = scratch[j];
            --j;
        }
    }

    long long reduced = 0;
    int steps = (total + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (steps > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vuint32m1_t lane_parity = __riscv_vand_vx_u32m1(vid, 1u, vlmax);

        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

        int t = 0;
        while (t < steps) {
            const int rem = steps - t;
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

            const unsigned int base_parity = (unsigned int)t & 1u;
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(lane_parity, base_parity, vlmax);
            m_even = __riscv_vmand_mm_b32(m_active, m_even, vlmax);

            const vint32m1_t vv = __riscv_vlse32_v_i32m1_m(
                m_active, (const int32_t *)(dst + left + (ptrdiff_t)t * stride), byte_stride, vlmax);

            vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv, gate, vlmax);
            m_ge = __riscv_vmand_mm_b32(m_active, m_ge, vlmax);

            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, gate, vlmax);
            vbool32_t m_even_lt = __riscv_vmand_mm_b32(m_even, m_lt, vlmax);

            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(vzero32, vv, m_ge, vlmax);
            const vint32m1_t v_minus_gate = __riscv_vsub_vx_i32m1(vv, gate, vlmax);
            contrib = __riscv_vmerge_vvm_i32m1(contrib, v_minus_gate, m_even_lt, vlmax);

            vacc64 = __riscv_vadd_vv_i64m2(vacc64, __riscv_vsext_vf2_i64m2(contrib, vlmax), vlmax);
            t += (int)vlmax;
        }

        const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc64, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        reduced = __riscv_vmv_x_s_i64m1_i64(vred);
    }

    return reduced;
}
