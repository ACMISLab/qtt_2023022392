/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2455
 * Dataset record id: teacher::codenet_5925b2a6f1e7ce32_variant_a::grounded_direct_v1
 * sample_id: codenet_5925b2a6f1e7ce32_variant_a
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
unsigned long reduce_strided_gcd_if_ge(const unsigned long *arr, unsigned long len, unsigned long stride, unsigned long threshold) {
    if (arr == 0 || len == 0 || stride == 0) return 0;

    unsigned long acc = 0;
    unsigned long i = 0;

    while (i < len) {
        unsigned long cur = arr[i];
        if (cur >= threshold) {
            if (acc == 0) {
                acc = cur;
            } else {
                unsigned long a = acc;
                unsigned long b = cur;
                while (a != 0 && b != 0) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                acc = (a == 0) ? b : a;
            }
        }
        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long reduce_strided_gcd_if_ge(const unsigned long *arr, unsigned long len,
                                      unsigned long stride,
                                      unsigned long threshold)
{
    if (arr == 0 || len == 0 || stride == 0) return 0;

    unsigned long count = 1 + (len - 1) / stride;

    size_t vl = __riscv_vsetvl_e64m1((size_t)-1);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vl);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);

    const uint64_t *base = (const uint64_t *)(const void *)arr;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long);

    for (unsigned long j = 0; j < count; j += (unsigned long)vl) {
        unsigned long rem = count - j;
        vbool64_t m_valid = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vl);

        const uint64_t *chunk_base = base + (ptrdiff_t)j * (ptrdiff_t)stride;
        vuint64m1_t vcur = __riscv_vlse64_v_u64m1_m(m_valid, chunk_base,
                                                    byte_stride, vl);

        vbool64_t m_ge = __riscv_vmsgeu_vx_u64m1_b64(vcur, threshold, vl);
        vbool64_t m = __riscv_vmand_mm_b64(m_valid, m_ge, vl);

        vbool64_t m_acc_zero = __riscv_vmseq_vx_u64m1_b64(vacc, 0, vl);
        vbool64_t m_set = __riscv_vmand_mm_b64(m, m_acc_zero, vl);
        vacc = __riscv_vmerge_vvm_u64m1(vacc, vcur, m_set, vl);

        vbool64_t m_gcd =
            __riscv_vmand_mm_b64(m, __riscv_vmnot_m_b64(m_acc_zero, vl), vl);

        if (__riscv_vcpop_m_b64(m_gcd, vl) != 0) {
            vuint64m1_t aa = vacc;
            vuint64m1_t bb = vcur;

            while (1) {
                vbool64_t bb_ne0 = __riscv_vmsne_vx_u64m1_b64(bb, 0, vl);
                vbool64_t m_active = __riscv_vmand_mm_b64(m_gcd, bb_ne0, vl);
                if (__riscv_vcpop_m_b64(m_active, vl) == 0) break;

                vuint64m1_t r = __riscv_vremu_vv_u64m1_m(m_active, aa, bb, vl);
                aa = __riscv_vmerge_vvm_u64m1(aa, bb, m_active, vl);
                bb = __riscv_vmerge_vvm_u64m1(bb, r, m_active, vl);
            }

            vacc = aa;
        }
    }

    unsigned long acc = 0;
    unsigned long lane_gcd[vl];
    __riscv_vse64_v_u64m1((uint64_t *)(void *)lane_gcd, vacc, vl);

    for (size_t k = 0; k < vl; ++k) {
        unsigned long x = lane_gcd[k];
        if (x == 0) continue;
        if (acc == 0) {
            acc = x;
        } else {
            unsigned long a = acc;
            unsigned long b = x;
            while (b != 0) {
                unsigned long t = a % b;
                a = b;
                b = t;
            }
            acc = a;
            if (acc == 1) break;
        }
    }

    return acc;
}
