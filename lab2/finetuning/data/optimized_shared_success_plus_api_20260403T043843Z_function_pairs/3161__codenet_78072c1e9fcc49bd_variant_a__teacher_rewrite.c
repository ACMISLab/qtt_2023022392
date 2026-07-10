/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3161
 * Dataset record id: teacher::codenet_78072c1e9fcc49bd_variant_a::grounded_direct_v1
 * sample_id: codenet_78072c1e9fcc49bd_variant_a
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
unsigned long long reduce_gcd_strided_if(const unsigned long long *data, int length, int stride, unsigned long long threshold) {
    if (!data || length <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    unsigned long long acc = 0;

    while (i < length) {
        unsigned long long v = *(data + i * stride);

        if (v >= threshold && v != 0) {
            if (acc == 0) {
                acc = v;
            } else {
                unsigned long long m = acc;
                unsigned long long n = v;

                while (n != 0) {
                    unsigned long long r = m % n;
                    m = n;
                    n = r;
                }

                acc = m;
                if (acc == 1) {
                    break;
                }
            }
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_gcd_strided_if(const unsigned long long *data, int length, int stride,
                                        unsigned long long threshold)
{
    if (!data || length <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride =
        (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned long long);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)length);
    vuint64m1_t vacc = __riscv_vmv_v_x_u64m1(0, vlmax);

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(length - i));
        const uint64_t *base =
            (const uint64_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vuint64m1_t v = __riscv_vlse64_v_u64m1(base, byte_stride, vl);

        vbool64_t m_ge = __riscv_vmsgeu_vx_u64m1_b64(v, threshold, vl);
        vbool64_t m_nz = __riscv_vmsne_vx_u64m1_b64(v, 0, vl);
        vbool64_t m_sel = __riscv_vmand_mm_b64(m_ge, m_nz, vl);

        vuint64m1_t v0 = __riscv_vmv_v_x_u64m1(0, vl);
        vuint64m1_t vsel = __riscv_vmerge_vvm_u64m1(v0, v, m_sel, vl);

        vuint64m1_t m = vacc;
        vuint64m1_t n = vsel;
        while (1) {
            vbool64_t active = __riscv_vmsne_vx_u64m1_b64(n, 0, vl);
            if (__riscv_vcpop_m_b64(active, vl) == 0) break;
            vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, m, n, vl);
            m = __riscv_vmerge_vvm_u64m1(m, n, active, vl);
            n = __riscv_vmerge_vvm_u64m1(n, r, active, vl);
        }
        vacc = m;

        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e64m1(vlmax);
    vuint64m1_t v = vacc;
    for (size_t step = 1; step < vl; step <<= 1) {
        vuint64m1_t vshift = __riscv_vslidedown_vx_u64m1(v, step, vl);

        vuint64m1_t m = v;
        vuint64m1_t n = vshift;
        while (1) {
            vbool64_t active = __riscv_vmsne_vx_u64m1_b64(n, 0, vl);
            if (__riscv_vcpop_m_b64(active, vl) == 0) break;
            vuint64m1_t r = __riscv_vremu_vv_u64m1_m(active, m, n, vl);
            m = __riscv_vmerge_vvm_u64m1(m, n, active, vl);
            n = __riscv_vmerge_vvm_u64m1(n, r, active, vl);
        }
        v = m;
    }

    return (unsigned long long)__riscv_vmv_x_s_u64m1_u64(v);
}
