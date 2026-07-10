/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6519
 * Dataset record id: teacher::codenet_1c4df35d75538df5_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1c4df35d75538df5_variant_a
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
unsigned long long rank_strided_updates(const unsigned int *values,
                                        const unsigned int *selects,
                                        unsigned long long *out,
                                        int n,
                                        int stride) {
    if (values == 0 || selects == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned long long total = 0ULL;

    for (int i = 0; i < n; ++i) {
        long long off = (long long)i * (long long)stride;
        unsigned int x = values[off];
        unsigned int y = selects[i];

        if (y > x) {
            y = x;
        }
        if (y > x / 2U) {
            y = x - y;
        }

        unsigned long long coeff = 1ULL;
        for (unsigned int j = 0; j < y; ++j) {
            coeff = (coeff * (unsigned long long)(x - j)) / (unsigned long long)(j + 1U);
        }

        if (i > 0 && values[off - stride] > x) {
            coeff = coeff / 2ULL + (unsigned long long)(x & 1U);
        }

        out[i] = coeff;
        total += coeff;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long rank_strided_updates(const unsigned int *values, const unsigned int *selects, unsigned long long *out, int n, int stride)
{
    if (values == 0 || selects == 0 || out == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned int x0 = values[0];
    unsigned int y0 = selects[0];
    if (y0 > x0) {
        y0 = x0;
    }
    if (y0 > x0 / 2U) {
        y0 = x0 - y0;
    }
    unsigned long long coeff0 = 1ULL;
    for (unsigned int j = 0; j < y0; ++j) {
        coeff0 = (coeff0 * (unsigned long long)(x0 - j)) / (unsigned long long)(j + 1U);
    }
    out[0] = coeff0;
    if (n == 1) {
        return coeff0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - 1));
    vuint64m1_t vtotal = __riscv_vmv_v_x_u64m1(0ULL, vlmax);

    int i = 1;
    while (i < n) {
        size_t remaining = (size_t)(n - i);
        size_t vl = __riscv_vsetvl_e32mf2(remaining);

        const unsigned int *base = values + (long long)i * (long long)stride;
        vuint32mf2_t vx = __riscv_vlse32_v_u32mf2((const uint32_t *)base, byte_stride, vl);
        vuint32mf2_t vy = __riscv_vle32_v_u32mf2((const uint32_t *)(selects + i), vl);

        vy = __riscv_vminu_vv_u32mf2(vy, vx, vl);
        vuint32mf2_t vhalf = __riscv_vsrl_vx_u32mf2(vx, 1, vl);
        vbool64_t m_gt_half = __riscv_vmsgtu_vv_u32mf2_b64(vy, vhalf, vl);
        vuint32mf2_t vy_alt = __riscv_vsub_vv_u32mf2(vx, vy, vl);
        vy = __riscv_vmerge_vvm_u32mf2(vy, vy_alt, m_gt_half, vl);

        vuint64m1_t vcoeff = __riscv_vmv_v_x_u64m1(1ULL, vl);
        vuint32mf2_t vj = __riscv_vmv_v_x_u32mf2(0U, vl);
        vbool64_t m_active = __riscv_vmsltu_vv_u32mf2_b64(vj, vy, vl);
        while (__riscv_vcpop_m_b64(m_active, vl) != 0) {
            vuint32mf2_t vnum32 = __riscv_vsub_vv_u32mf2(vx, vj, vl);
            vuint32mf2_t vden32 = __riscv_vadd_vx_u32mf2(vj, 1U, vl);
            vuint64m1_t vnum64 = __riscv_vwcvtu_x_x_v_u64m1(vnum32, vl);
            vuint64m1_t vden64 = __riscv_vwcvtu_x_x_v_u64m1(vden32, vl);
            vuint64m1_t vprod = __riscv_vmul_vv_u64m1(vcoeff, vnum64, vl);
            vuint64m1_t vquot = __riscv_vdivu_vv_u64m1(vprod, vden64, vl);
            vcoeff = __riscv_vmerge_vvm_u64m1(vcoeff, vquot, m_active, vl);

            vuint32mf2_t vj1 = __riscv_vadd_vx_u32mf2(vj, 1U, vl);
            vj = __riscv_vmerge_vvm_u32mf2(vj, vj1, m_active, vl);
            m_active = __riscv_vmsltu_vv_u32mf2_b64(vj, vy, vl);
        }

        const unsigned int *prev_base = values + (long long)(i - 1) * (long long)stride;
        vuint32mf2_t vx_prev = __riscv_vlse32_v_u32mf2((const uint32_t *)prev_base, byte_stride, vl);
        vbool64_t m_prev_gt = __riscv_vmsgtu_vv_u32mf2_b64(vx_prev, vx, vl);
        if (__riscv_vcpop_m_b64(m_prev_gt, vl) != 0) {
            vuint64m1_t vhalf64 = __riscv_vsrl_vx_u64m1(vcoeff, 1, vl);
            vuint32mf2_t vx_lsb = __riscv_vand_vx_u32mf2(vx, 1U, vl);
            vuint64m1_t vlsb64 = __riscv_vwcvtu_x_x_v_u64m1(vx_lsb, vl);
            vuint64m1_t vadj = __riscv_vadd_vv_u64m1(vhalf64, vlsb64, vl);
            vcoeff = __riscv_vmerge_vvm_u64m1(vcoeff, vadj, m_prev_gt, vl);
        }

        __riscv_vse64_v_u64m1((uint64_t *)(out + i), vcoeff, vl);
        vtotal = __riscv_vadd_vv_u64m1(vtotal, vcoeff, vl);

        i += (int)vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0ULL, vlmax);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m1_u64m1(vtotal, vzero, vlmax);
    unsigned long long vec_sum = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vsum);
    return coeff0 + vec_sum;
}
