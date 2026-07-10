/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4230
 * Dataset record id: teacher::codenet_a25433f0648ed4f2_variant_a::grounded_direct_v1
 * sample_id: codenet_a25433f0648ed4f2_variant_a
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
int collect_strided_limited_prefix(const int *src, int n, int first, int stride, int sum_limit, int *dst_prefix)
{
    if (src == 0 || dst_prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (first < 0) {
        first = 0;
    }
    if (first >= n) {
        return 0;
    }

    int sum = 0;
    int written = 0;

    for (int i = first; i < n; i += stride) {
        int v = *(src + i);
        if (v <= 0) {
            continue;
        }

        if (sum + v > sum_limit) {
            break;
        }

        sum += v;
        dst_prefix[written] = sum;

        if ((written & 1) == 1 && dst_prefix[written] < sum_limit) {
            dst_prefix[written] += 1;
        }

        written++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_limited_prefix(const int *src, int n, int first, int stride, int sum_limit, int *dst_prefix)
{
    if (src == 0 || dst_prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (first < 0) {
        first = 0;
    }
    if (first >= n) {
        return 0;
    }

    int sum = 0;
    int written = 0;

    int count = (n - 1 - first) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int processed = 0; processed < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
        const int *base = src + (ptrdiff_t)first + (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        size_t k = (size_t)__riscv_vcpop_m_b32(m_pos, vl);

        if (k != 0) {
            vint32m1_t vpos = __riscv_vcompress_vm_i32m1(v, m_pos, vl);

            size_t vlpos = __riscv_vsetvl_e32m1(k);
            vint32m1_t scan = vpos;

            for (size_t off = 1; off < vlpos; off <<= 1) {
                vint32m1_t shifted =
                    __riscv_vslideup_vx_i32m1(__riscv_vmv_v_x_i32m1(0, vlpos), scan, off, vlpos);
                scan = __riscv_vadd_vv_i32m1(scan, shifted, vlpos);
            }

            vint32m1_t vout = __riscv_vadd_vx_i32m1(scan, sum, vlpos);
            vbool32_t m_ok = __riscv_vmsle_vx_i32m1_b32(vout, sum_limit, vlpos);
            size_t accept = (size_t)__riscv_vcpop_m_b32(m_ok, vlpos);

            if (accept != 0) {
                size_t vlacc = __riscv_vsetvl_e32m1(accept);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vlacc);
                vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)written, vlacc);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vind, 1u, vlacc);

                vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vlacc);
                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vout, sum_limit, vlacc);
                vbool32_t m_adj = __riscv_vmand_mm_b32(m_odd, m_lt, vlacc);

                vint32m1_t vout_inc = __riscv_vadd_vx_i32m1(vout, 1, vlacc);
                vint32m1_t vstore = __riscv_vmerge_vvm_i32m1(vout, vout_inc, m_adj, vlacc);

                __riscv_vse32_v_i32m1((int32_t *)(dst_prefix + written), vstore, vlacc);

                vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, accept - 1, vlacc);
                sum = __riscv_vmv_x_s_i32m1_i32(vlast);
                written += (int)accept;
            }

            if (accept < k) {
                return written;
            }
        }

        processed += (int)vl;
    }

    return written;
}
