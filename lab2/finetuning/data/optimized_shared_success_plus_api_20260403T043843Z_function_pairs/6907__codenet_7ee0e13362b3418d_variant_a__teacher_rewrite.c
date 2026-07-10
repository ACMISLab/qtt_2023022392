/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6907
 * Dataset record id: teacher::codenet_7ee0e13362b3418d_variant_a::grounded_direct_v1
 * sample_id: codenet_7ee0e13362b3418d_variant_a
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
int select_stride_prime_accum(const int *input, int n, int stride, int threshold,
                              int *out_index, int *out_prefix_sum,
                              unsigned char *is_composite) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        is_composite[i] = 0;
    }
    if (n > 0) is_composite[0] = 1;
    if (n > 1) is_composite[1] = 1;

    for (int i = 2; i < n; ++i) {
        if (is_composite[i] == 0) {
            for (int j = i + i; j < n; j += i) {
                is_composite[j] = 1;
            }
        }
    }

    int kept = 0;
    int running = 0;
    for (int i = 0; i < n; i += stride) {
        int v = input[i];
        if (is_composite[i] == 0 && v > threshold) {
            running += v;
            out_index[kept] = i;
            out_prefix_sum[kept] = running;
            ++kept;
        } else if (v < 0) {
            running += v;
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_prime_accum(const int *input, int n, int stride, int threshold, int *out_index, int *out_prefix_sum,
                              unsigned char *is_composite)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        is_composite[i] = 0;
    }
    if (n > 0) {
        is_composite[0] = 1;
    }
    if (n > 1) {
        is_composite[1] = 1;
    }

    for (int i = 2; i < n; ++i) {
        if (is_composite[i] == 0) {
            for (int j = i + i; j < n; j += i) {
                is_composite[j] = 1;
            }
        }
    }

    int kept = 0;
    int running = 0;
    const int count = (n + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const ptrdiff_t cbyte_stride = (ptrdiff_t)stride;

    const int *p = input;
    const uint8_t *pc = (const uint8_t *)is_composite;

    for (int k = 0; k < count;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);
        const vuint8mf4_t comp = __riscv_vlse8_v_u8mf4(pc, cbyte_stride, vl);

        const vbool32_t m_prime_idx = __riscv_vmseq_vx_u8mf4_b32(comp, 0, vl);
        const vbool32_t m_gt_thr = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
        const vbool32_t m_keep = __riscv_vmand_mm_b32(m_prime_idx, m_gt_thr, vl);
        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        const vbool32_t m_inc = __riscv_vmor_mm_b32(m_keep, m_neg, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vinc = vzero;
        vinc = __riscv_vadd_vv_i32m1_m(m_inc, vinc, v, vl);

        vint32m1_t vprefix = vinc;
        for (size_t off = 1; off < vl; off <<= 1) {
            const vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, off, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
        }

        const vint32m1_t vrun = __riscv_vadd_vx_i32m1(vprefix, running, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        const vuint32m1_t vidx_u32 = __riscv_vmul_vx_u32m1(vk, (uint32_t)stride, vl);
        const vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u32);

        const vuint32m1_t vio = __riscv_viota_m_u32m1(m_keep, vl);
        const vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vio, (uint32_t)kept, vl);
        const vuint32m1_t vpos_b = __riscv_vmul_vx_u32m1(vpos, 4u, vl);

        __riscv_vsuxei32_v_i32m1_m(m_keep, out_index, vpos_b, vidx, vl);
        __riscv_vsuxei32_v_i32m1_m(m_keep, out_prefix_sum, vpos_b, vrun, vl);

        kept += (int)__riscv_vcpop_m_b32(m_keep, vl);

        const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vrun, (size_t)(vl - 1), vl);
        running = __riscv_vmv_x_s_i32m1_i32(vlast);

        p += (ptrdiff_t)vl * (ptrdiff_t)stride;
        pc += (ptrdiff_t)vl * (ptrdiff_t)stride;
        k += (int)vl;
    }

    return kept;
}
