/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7002
 * Dataset record id: teacher::codenet_a68756c135775bed_variant_a::grounded_direct_v1
 * sample_id: codenet_a68756c135775bed_variant_a
 * split: val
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
int count_strided_target_segments(const int *arr, int n, int stride, int target) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int matches = 0;
    for (int offset = 0; offset < stride && offset < n; ++offset) {
        int left = offset;
        int sum = 0;
        for (int right = offset; right < n; right += stride) {
            sum += arr[right];
            while (left <= right && sum > target) {
                sum -= arr[left];
                left += stride;
            }
            if (sum == target) {
                ++matches;
                sum -= arr[left];
                left += stride;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_target_segments(const int *arr, int n, int stride, int target)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int matches_total = 0;
    int max_offset = (stride < n) ? stride : n;
    int offset_base = 0;

    while (offset_base < max_offset) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_offset - offset_base));
        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff_u = __riscv_vadd_vx_u32m1(vid_u, (uint32_t)offset_base, vl);
        vint32m1_t voff = __riscv_vreinterpret_v_u32m1_i32m1(voff_u);

        vint32m1_t vleft = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vmatches = __riscv_vmv_v_x_i32m1(0, vl);

        int max_t = (n - 1) / stride + 1;
        for (int t = 0; t < max_t; ++t) {
            int base = t * stride + offset_base;
            if (base >= n) {
                break;
            }

            vuint32m1_t vbase_u = __riscv_vadd_vx_u32m1(voff_u, (uint32_t)(t * stride), vl);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vbase_u, (uint32_t)n, vl);
            if (__riscv_vcpop_m_b32(m_active, vl) == 0) {
                break;
            }

            const int32_t *cur_ptr = (const int32_t *)(arr + base);
            vint32m1_t vval = __riscv_vle32_v_i32m1_m(m_active, cur_ptr, vl);
            vsum = __riscv_vadd_vv_i32m1_m(m_active, vsum, vval, vl);

            for (;;) {
                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vsum, target, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vleft, t, vl);
                vbool32_t m_shrink = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_active, m_gt, vl), m_le, vl);
                if (__riscv_vcpop_m_b32(m_shrink, vl) == 0) {
                    break;
                }

                vint32m1_t vidx = __riscv_vmul_vx_i32m1(vleft, stride, vl);
                vidx = __riscv_vadd_vv_i32m1(vidx, voff, vl);
                vuint32m1_t vbyte = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
                vbyte = __riscv_vsll_vx_u32m1(vbyte, 2, vl);

                vint32m1_t vleftval =
                    __riscv_vluxei32_v_i32m1_m(m_shrink, (const int32_t *)arr, vbyte, vl);
                vsum = __riscv_vsub_vv_i32m1_m(m_shrink, vsum, vleftval, vl);
                vleft = __riscv_vadd_vx_i32m1_m(m_shrink, vleft, 1, vl);
            }

            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
            m_eq = __riscv_vmand_mm_b32(m_eq, m_active, vl);
            if (__riscv_vcpop_m_b32(m_eq, vl) != 0) {
                vmatches = __riscv_vadd_vx_i32m1_m(m_eq, vmatches, 1, vl);

                vint32m1_t vidx = __riscv_vmul_vx_i32m1(vleft, stride, vl);
                vidx = __riscv_vadd_vv_i32m1(vidx, voff, vl);
                vuint32m1_t vbyte = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
                vbyte = __riscv_vsll_vx_u32m1(vbyte, 2, vl);

                vint32m1_t vleftval =
                    __riscv_vluxei32_v_i32m1_m(m_eq, (const int32_t *)arr, vbyte, vl);
                vsum = __riscv_vsub_vv_i32m1_m(m_eq, vsum, vleftval, vl);
                vleft = __riscv_vadd_vx_i32m1_m(m_eq, vleft, 1, vl);
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vmatches, vzero, vl);
        matches_total += __riscv_vmv_x_s_i32m1_i32(vs);

        offset_base += (int)vl;
    }

    return matches_total;
}
