/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4749
 * Dataset record id: teacher::codenet_b8d9f7b7523bf29b_variant_a::grounded_direct_v1
 * sample_id: codenet_b8d9f7b7523bf29b_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long update_stride_totients(const int *input, int *output, int length, int stride, int threshold) {
    long long sum = 0;
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; i += stride) {
        long long x = input[i];
        if (x < 0) {
            x = -x;
        }

        if (x <= 1) {
            output[i] = (int)x;
            sum += x;
            continue;
        }

        long long n = x;
        long long phi = x;

        for (long long p = 2; p * p <= n; ++p) {
            if (n % p == 0) {
                int cnt = 0;
                while (n % p == 0) {
                    n /= p;
                    ++cnt;
                }
                phi -= phi / p;
                if (cnt > 1 && ((i / stride) & 1)) {
                    phi -= (cnt - 1);
                }
            }
        }

        if (n > 1) {
            phi -= phi / n;
        }

        if (phi < 0) {
            phi = 0;
        }

        if (threshold > 0 && phi > threshold) {
            output[i] = threshold;
            sum += threshold;
        } else {
            output[i] = (int)phi;
            sum += phi;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long update_stride_totients(const int *input, int *output, int length, int stride, int threshold)
{
    if (input == 0 || output == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vsum_acc = __riscv_vmv_v_x_u64m1(0, vlmax);

    for (int t = 0; t < count; ) {
        size_t vl = __riscv_vsetvl_e32mf2((size_t)(count - t));

        const uint32_t *in_ptr = (const uint32_t *)(input + (ptrdiff_t)t * (ptrdiff_t)stride);
        vuint32mf2_t vbits = __riscv_vlse32_v_u32mf2(in_ptr, byte_stride, vl);

        vuint32mf2_t vsignbit = __riscv_vsrl_vx_u32mf2(vbits, 31, vl);
        vuint32mf2_t vsignmask = __riscv_vrsub_vx_u32mf2(vsignbit, 0, vl);
        vuint32mf2_t vx = __riscv_vxor_vv_u32mf2(vbits, vsignmask, vl);
        vx = __riscv_vsub_vv_u32mf2(vx, vsignmask, vl);

        vuint32mf2_t vn = vx;
        vuint32mf2_t vphi = vx;

        vuint32mf2_t vidx = __riscv_vid_v_u32mf2(vl);
        vidx = __riscv_vadd_vx_u32mf2(vidx, (uint32_t)t, vl);
        vuint32mf2_t vodd = __riscv_vand_vx_u32mf2(vidx, 1u, vl);
        vbool64_t modd = __riscv_vmsne_vx_u32mf2_b64(vodd, 0u, vl);

        for (uint32_t p = 2; ; ++p) {
            uint32_t p_sq = p * p;
            vbool64_t m_lt = __riscv_vmsltu_vx_u32mf2_b64(vn, p_sq, vl);
            vbool64_t m_cont = __riscv_vmnot_m_b64(m_lt, vl);
            if (__riscv_vcpop_m_b64(m_cont, vl) == 0) {
                break;
            }

            vuint32mf2_t vrem = __riscv_vremu_vx_u32mf2(vn, p, vl);
            vbool64_t m_div = __riscv_vmseq_vx_u32mf2_b64(vrem, 0u, vl);
            m_div = __riscv_vmand_mm_b64(m_div, m_cont, vl);
            if (__riscv_vcpop_m_b64(m_div, vl) == 0) {
                continue;
            }

            vbool64_t m_started = m_div;
            vuint32mf2_t vcnt = __riscv_vmv_v_x_u32mf2(0u, vl);

            do {
                vn = __riscv_vdivu_vx_u32mf2_m(m_div, vn, p, vl);
                vcnt = __riscv_vadd_vx_u32mf2_m(m_div, vcnt, 1u, vl);
                vrem = __riscv_vremu_vx_u32mf2(vn, p, vl);
                m_div = __riscv_vmseq_vx_u32mf2_b64(vrem, 0u, vl);
                m_div = __riscv_vmand_mm_b64(m_div, m_started, vl);
            } while (__riscv_vcpop_m_b64(m_div, vl) != 0);

            vuint32mf2_t vphi_div = __riscv_vdivu_vx_u32mf2(vphi, p, vl);
            vphi = __riscv_vsub_vv_u32mf2_m(m_started, vphi, vphi_div, vl);

            vbool64_t m_cntgt1 = __riscv_vmsgtu_vx_u32mf2_b64(vcnt, 1u, vl);
            vbool64_t m_extra = __riscv_vmand_mm_b64(m_cntgt1, modd, vl);
            if (__riscv_vcpop_m_b64(m_extra, vl) != 0) {
                vuint32mf2_t vcnt_m1 = __riscv_vsub_vx_u32mf2(vcnt, 1u, vl);
                vphi = __riscv_vsub_vv_u32mf2_m(m_extra, vphi, vcnt_m1, vl);
            }
        }

        vbool64_t m_ngt1 = __riscv_vmsgtu_vx_u32mf2_b64(vn, 1u, vl);
        if (__riscv_vcpop_m_b64(m_ngt1, vl) != 0) {
            vuint32mf2_t vphi_divn = __riscv_vdivu_vv_u32mf2(vphi, vn, vl);
            vphi = __riscv_vsub_vv_u32mf2_m(m_ngt1, vphi, vphi_divn, vl);
        }

        if (threshold > 0) {
            vphi = __riscv_vminu_vx_u32mf2(vphi, (uint32_t)threshold, vl);
        }

        uint32_t *out_ptr = (uint32_t *)(output + (ptrdiff_t)t * (ptrdiff_t)stride);
        __riscv_vsse32_v_u32mf2(out_ptr, byte_stride, vphi, vl);

        vuint64m1_t vphi64 = __riscv_vwaddu_vx_u64m1(vphi, 0u, vl);
        vsum_acc = __riscv_vadd_vv_u64m1(vsum_acc, vphi64, vl);

        t += (int)vl;
    }

    vlmax = __riscv_vsetvl_e64m1(vlmax);
    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m1_u64m1(vsum_acc, vzero, vlmax);
    uint64_t sum_buf[1];
    __riscv_vse64_v_u64m1(sum_buf, vred, 1);
    return (long long)sum_buf[0];
}
