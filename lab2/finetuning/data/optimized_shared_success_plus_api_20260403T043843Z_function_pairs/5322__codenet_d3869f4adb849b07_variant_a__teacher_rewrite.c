/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5322
 * Dataset record id: teacher::codenet_d3869f4adb849b07_variant_a::grounded_direct_v1
 * sample_id: codenet_d3869f4adb849b07_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
unsigned long long adjust_samples_by_factor_runs(const unsigned long long *src,
                                                 unsigned long long *dst,
                                                 unsigned int count,
                                                 unsigned int stride)
{
    unsigned long long total = 0;
    unsigned int i;

    if (src == 0 || dst == 0 || stride == 0) {
        return 0;
    }

    for (i = 0; i < count; ++i) {
        unsigned long long x = src[(unsigned long long)i * stride];
        unsigned long long residue = x;
        unsigned long long penalty = 0;
        unsigned long long d;

        for (d = 2; d <= residue / d; ++d) {
            if (residue % d != 0) {
                continue;
            }

            {
                unsigned long long run = 0;
                while (residue % d == 0) {
                    residue /= d;
                    ++run;
                }

                if (run > 1) {
                    penalty += run * d;
                } else {
                    penalty += d;
                }
            }
        }

        if (residue > 1) {
            penalty += residue;
        }

        {
            unsigned long long y;
            if ((i & 1U) == 0) {
                y = (x > penalty) ? (x - penalty) : 0;
            } else {
                y = x + (penalty >> 1);
            }

            dst[(unsigned long long)i * stride] = y;
            total += y;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long adjust_samples_by_factor_runs(const unsigned long long *src,
                                                 unsigned long long *dst,
                                                 unsigned int count,
                                                 unsigned int stride)
{
    if (src == 0 || dst == 0 || stride == 0) {
        return 0;
    }

    if (count == 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)((unsigned long long)stride * (unsigned long long)sizeof(unsigned long long));
    const size_t vl = __riscv_vsetvlmax_e64m1();
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    vuint64m1_t vtotal = __riscv_vmv_v_x_u64m1(0, vl);
    const vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);

    for (size_t base = 0; base < (size_t)count; base += vl) {
        size_t remaining = (size_t)count - base;
        vbool64_t m_valid = __riscv_vmsltu_vx_u64m1_b64(vid, (unsigned long long)remaining, vl);

        const uint64_t *src_base = (const uint64_t *)(src + (unsigned long long)base * (unsigned long long)stride);
        vuint64m1_t vx_raw = (stride == 1U) ? __riscv_vle64_v_u64m1_m(m_valid, src_base, vl)
                                            : __riscv_vlse64_v_u64m1_m(m_valid, src_base, byte_stride, vl);

        vuint64m1_t vx = vzero;
        vx = __riscv_vadd_vv_u64m1_m(m_valid, vx, vx_raw, vl);

        vuint64m1_t vres = vx;
        vuint64m1_t vpen = vzero;

        uint64_t d = 2;
        for (;;) {
            if (d > 4294967295ULL) {
                break;
            }

            uint64_t dd = d * d;
            vbool64_t m_cont = __riscv_vmsgeu_vx_u64m1_b64(vres, dd, vl);
            m_cont = __riscv_vmand_mm_b64(m_cont, m_valid, vl);

            if (__riscv_vcpop_m_b64(m_cont, vl) == 0) {
                break;
            }

            vuint64m1_t vrem = __riscv_vremu_vx_u64m1(vres, d, vl);
            vbool64_t m_run = __riscv_vmseq_vx_u64m1_b64(vrem, 0ULL, vl);
            m_run = __riscv_vmand_mm_b64(m_run, m_cont, vl);

            if (__riscv_vcpop_m_b64(m_run, vl) != 0) {
                vuint64m1_t vrun = vzero;

                do {
                    vres = __riscv_vdivu_vx_u64m1_m(m_run, vres, d, vl);
                    vrun = __riscv_vadd_vx_u64m1_m(m_run, vrun, 1ULL, vl);
                    vrem = __riscv_vremu_vx_u64m1(vres, d, vl);
                    m_run = __riscv_vmseq_vx_u64m1_b64(vrem, 0ULL, vl);
                    m_run = __riscv_vmand_mm_b64(m_run, m_cont, vl);
                } while (__riscv_vcpop_m_b64(m_run, vl) != 0);

                vbool64_t m_eq1 = __riscv_vmseq_vx_u64m1_b64(vrun, 1ULL, vl);
                vbool64_t m_gt1 = __riscv_vmsgtu_vx_u64m1_b64(vrun, 1ULL, vl);

                vpen = __riscv_vadd_vx_u64m1_m(m_eq1, vpen, d, vl);

                vuint64m1_t vrun_d = __riscv_vmul_vx_u64m1(vrun, d, vl);
                vpen = __riscv_vadd_vv_u64m1_m(m_gt1, vpen, vrun_d, vl);
            }

            if (d == 2ULL) {
                d = 3ULL;
            } else {
                d += 2ULL;
            }
        }

        vbool64_t m_resgt1 = __riscv_vmsgtu_vx_u64m1_b64(vres, 1ULL, vl);
        m_resgt1 = __riscv_vmand_mm_b64(m_resgt1, m_valid, vl);
        vpen = __riscv_vadd_vv_u64m1_m(m_resgt1, vpen, vres, vl);

        vuint64m1_t vindex = __riscv_vadd_vx_u64m1(vid, (uint64_t)base, vl);
        vuint64m1_t vpar = __riscv_vand_vx_u64m1(vindex, 1ULL, vl);
        vbool64_t m_even = __riscv_vmseq_vx_u64m1_b64(vpar, 0ULL, vl);
        m_even = __riscv_vmand_mm_b64(m_even, m_valid, vl);

        vbool64_t m_xgt = __riscv_vmsgtu_vv_u64m1_b64(vx, vpen, vl);
        m_xgt = __riscv_vmand_mm_b64(m_xgt, m_valid, vl);

        vuint64m1_t vdiff = __riscv_vsub_vv_u64m1(vx, vpen, vl);
        vuint64m1_t y_even = vzero;
        y_even = __riscv_vadd_vv_u64m1_m(m_xgt, y_even, vdiff, vl);

        vuint64m1_t vpen_half = __riscv_vsrl_vx_u64m1(vpen, 1ULL, vl);
        vuint64m1_t y_odd = __riscv_vadd_vv_u64m1(vx, vpen_half, vl);

        vuint64m1_t vy = y_odd;
        vuint64m1_t vdelta = __riscv_vsub_vv_u64m1(y_even, vy, vl);
        vy = __riscv_vadd_vv_u64m1_m(m_even, vy, vdelta, vl);

        uint64_t *dst_base = (uint64_t *)(dst + (unsigned long long)base * (unsigned long long)stride);
        if (stride == 1U) {
            __riscv_vse64_v_u64m1_m(m_valid, dst_base, vy, vl);
        } else {
            __riscv_vsse64_v_u64m1_m(m_valid, dst_base, byte_stride, vy, vl);
        }

        vtotal = __riscv_vadd_vv_u64m1_m(m_valid, vtotal, vy, vl);
    }

    vuint64m1_t vsum = __riscv_vredsum_vs_u64m1_u64m1(vtotal, vzero, vl);
    uint64_t out[1];
    __riscv_vse64_v_u64m1(out, vsum, 1);
    return (unsigned long long)out[0];
}
