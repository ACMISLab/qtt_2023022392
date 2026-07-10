/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4541
 * Dataset record id: teacher::codenet_af9d021346ce8806_variant_a::grounded_direct_v1
 * sample_id: codenet_af9d021346ce8806_variant_a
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
unsigned long long stride_gcd_filter(unsigned long long *data, int n, int stride, unsigned long long cutoff) {
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    int idx = 0;
    unsigned long long acc = 0ULL;

    while (idx < n) {
        unsigned long long cur = data[idx];

        if (acc == 0ULL) {
            acc = cur;
        } else if (cur != 0ULL) {
            unsigned long long a = acc;
            unsigned long long b = cur;
            while (a != 0ULL && b != 0ULL) {
                if (a > b) {
                    a -= b;
                } else {
                    b -= a;
                }
            }
            acc = a + b;
        }

        if (cur > cutoff) {
            if (cur > acc) {
                data[idx] = cur - acc;
            } else {
                data[idx] = 0ULL;
            }
        } else {
            data[idx] = cur + (acc & 1ULL);
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long stride_gcd_filter(unsigned long long *data, int n, int stride, unsigned long long cutoff)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    int idx = 0;
    unsigned long long acc = 0ULL;
    const ptrdiff_t byte_stride =
        (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long long);

    while (idx < n) {
        size_t remaining = (size_t)((n - idx + stride - 1) / stride);
        size_t vl = __riscv_vsetvl_e64m1(remaining);

        const uint64_t *base = (const uint64_t *)(data + idx);
        vuint64m1_t vcur = __riscv_vlse64_v_u64m1(base, byte_stride, vl);

        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);

        vuint64m1_t vacc = vcur;
        for (size_t off = 1; off < vl; off <<= 1) {
            vuint64m1_t shifted =
                __riscv_vslideup_vx_u64m1(vzero, vacc, off, vl);

            vuint64m1_t a = vacc;
            vuint64m1_t b = shifted;
            while (1) {
                vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                if (__riscv_vcpop_m_b64(active, vl) == 0) {
                    break;
                }
                vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
            }
            vacc = a;
        }

        {
            vuint64m1_t a = vacc;
            vuint64m1_t b = __riscv_vmv_v_x_u64m1((uint64_t)acc, vl);
            while (1) {
                vbool64_t active = __riscv_vmsne_vx_u64m1_b64(b, 0, vl);
                if (__riscv_vcpop_m_b64(active, vl) == 0) {
                    break;
                }
                vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, a, b, vl);
                a = __riscv_vmerge_vvm_u64m1(a, b, active, vl);
                b = __riscv_vmerge_vvm_u64m1(b, r, active, vl);
            }
            vacc = a;
        }

        vbool64_t m_gt_cutoff = __riscv_vmsgtu_vx_u64m1_b64(vcur, cutoff, vl);

        vbool64_t m_gt_acc = __riscv_vmsgtu_vv_u64m1_b64(vcur, vacc, vl);
        vuint64m1_t sub = __riscv_vsub_vv_u64m1(vcur, vacc, vl);
        vuint64m1_t out_gt = __riscv_vmerge_vvm_u64m1(vzero, sub, m_gt_acc, vl);

        vuint64m1_t parity = __riscv_vand_vx_u64m1(vacc, 1, vl);
        vuint64m1_t out_le = __riscv_vadd_vv_u64m1(vcur, parity, vl);
        vuint64m1_t vout = __riscv_vmerge_vvm_u64m1(out_le, out_gt, m_gt_cutoff, vl);

        __riscv_vsse64_v_u64m1((uint64_t *)(data + idx), byte_stride, vout, vl);

        vuint64m1_t vlast = __riscv_vslidedown_vx_u64m1(vacc, vl - 1, vl);
        acc = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vlast);

        idx += (int)vl * stride;
    }

    return acc;
}
