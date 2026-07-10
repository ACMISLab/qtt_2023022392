/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4221
 * Dataset record id: teacher::codenet_a1e9749e95f83d43_variant_a::grounded_direct_v1
 * sample_id: codenet_a1e9749e95f83d43_variant_a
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
int reduce_strided_candidates(const int *src, unsigned char *mask, int n, int stride, int diff_threshold, long long *out_sum)
{
    if (src == 0 || mask == 0 || out_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    for (int i = 1; i < n; ++i) {
        int diff = src[i] - src[i - 1];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > diff_threshold) {
            int jump = stride + (i % (stride + 1)) + 1;
            for (int j = i; j < n; j += jump) {
                mask[j] = 1;
            }
        }
    }

    long long sum = 0;
    int kept = 0;
    for (int i = 0; i < n; i += stride) {
        if (!mask[i]) {
            const int *p = src + i;
            int left = (i > 0) ? *(p - 1) : *p;
            int right = (i + 1 < n) ? *(p + 1) : *p;
            sum += (long long)(*p + right - left);
            ++kept;
        } else if (src[i] < 0) {
            sum += src[i];
        }
    }

    *out_sum = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_candidates(const int *src, unsigned char *mask, int n, int stride, int diff_threshold, long long *out_sum)
{
    if (src == 0 || mask == 0 || out_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 0;
    }

    for (int i = 1; i < n; ++i) {
        int diff = src[i] - src[i - 1];
        if (diff < 0) {
            diff = -diff;
        }
        if (diff > diff_threshold) {
            int jump = stride + (i % (stride + 1)) + 1;
            for (int j = i; j < n; j += jump) {
                mask[j] = 1;
            }
        }
    }

    long long sum = 0;
    int kept = 0;

    if (!mask[0]) {
        const int *p = src;
        int left = *p;
        int right = (n > 1) ? *(p + 1) : *p;
        sum += (long long)(*p + right - left);
        ++kept;
    } else if (src[0] < 0) {
        sum += src[0];
    }

    if (n >= 2 && stride < n) {
        int interior_steps = (n - 2) / stride;
        if (interior_steps > 0) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
            const ptrdiff_t mask_stride = (ptrdiff_t)stride;

            const size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
            vuint64m2_t vkept = __riscv_vmv_v_x_u64m2(0, vl);

            const vuint64m2_t vone_u64 = __riscv_vmv_v_x_u64m2(1, vl);

            for (int p = 0; p < interior_steps; p += (int)vl) {
                const int rem = interior_steps - p;
                vbool32_t m_active;
                if ((size_t)rem < vl) {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vl);
                } else {
                    m_active = __riscv_vmset_m_b32(vl);
                }

                const int start_idx = (p + 1) * stride;

                vuint8mf4_t vmask = __riscv_vlse8_v_u8mf4_m(m_active, (const uint8_t *)(mask + start_idx),
                                                           mask_stride, vl);

                vbool32_t m_keep = __riscv_vmseq_vx_u8mf4_b32(vmask, 0, vl);
                m_keep = __riscv_vmand_mm_b32(m_keep, m_active, vl);

                vint32m1_t vcenter = __riscv_vlse32_v_i32m1_m(m_active, src + start_idx, byte_stride, vl);
                vint32m1_t vright = __riscv_vlse32_v_i32m1_m(m_active, src + start_idx + 1, byte_stride, vl);
                vint32m1_t vleft = __riscv_vlse32_v_i32m1_m(m_active, src + start_idx - 1, byte_stride, vl);

                vint32m1_t vexpr = __riscv_vsub_vv_i32m1(__riscv_vadd_vv_i32m1(vcenter, vright, vl), vleft, vl);
                vint64m2_t vexpr64 = __riscv_vsext_vf2_i64m2(vexpr, vl);
                vsum = __riscv_vadd_vv_i64m2_m(m_keep, vsum, vexpr64, vl);
                vkept = __riscv_vadd_vv_u64m2_m(m_keep, vkept, vone_u64, vl);

                vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
                vbool32_t m_notkeep = __riscv_vmxor_mm_b32(m_keep, m_active, vl);
                vbool32_t m_neg_masked = __riscv_vmand_mm_b32(m_notkeep, m_neg, vl);

                vint64m2_t vcenter64 = __riscv_vsext_vf2_i64m2(vcenter, vl);
                vsum = __riscv_vadd_vv_i64m2_m(m_neg_masked, vsum, vcenter64, vl);
            }

            vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
            long long interior_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vsum_red);

            vuint64m1_t vkept_red = __riscv_vredsum_vs_u64m2_u64m1(vkept, __riscv_vmv_v_x_u64m1(0, 1), vl);
            int interior_kept = (int)__riscv_vmv_x_s_u64m1_u64(vkept_red);

            sum += interior_sum;
            kept += interior_kept;
        }

        int last_idx = ((n - 1) / stride) * stride;
        if (last_idx == n - 1 && last_idx > 0) {
            if (!mask[last_idx]) {
                const int *p0 = src + last_idx;
                int left = *(p0 - 1);
                int right = *p0;
                sum += (long long)(*p0 + right - left);
                ++kept;
            } else if (src[last_idx] < 0) {
                sum += src[last_idx];
            }
        }
    }

    *out_sum = sum;
    return kept;
}
