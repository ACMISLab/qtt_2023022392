/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2554
 * Dataset record id: teacher::codenet_5c1b41093be4f202_variant_a::grounded_direct_v1
 * sample_id: codenet_5c1b41093be4f202_variant_a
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
int accumulate_digit_bins_strided(const int *input, int n, int stride, int *bins, int bin_count) {
    int i = 0;
    int total = 0;

    if (!input || !bins || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    while (i < n) {
        const int *p = input + i * stride;
        int v = *p;
        unsigned int mag;
        int digits = 1;
        int b;

        if (v < 0) {
            mag = (unsigned int)(-(v + 1)) + 1u;
        } else {
            mag = (unsigned int)v;
        }

        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        b = digits - 1;
        if (b >= bin_count) {
            b = bin_count - 1;
        }

        if ((v & 1) == 0) {
            bins[b] += v;
        } else if (v >= 0) {
            bins[b] += v / 2;
        } else {
            unsigned int half = ((unsigned int)(-(v + 1)) + 1u) / 2u;
            bins[b] -= (int)half;
        }

        total += bins[b];
        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_digit_bins_strided(const int *input, int n, int stride, int *bins, int bin_count)
{
    int total = 0;

    if (!input || !bins || n <= 0 || stride <= 0 || bin_count <= 0) {
        return 0;
    }

    const int active_bins = (bin_count < 10) ? bin_count : 10;
    int local_bins[10];
    for (int k = 0; k < active_bins; ++k) {
        local_bins[k] = bins[k];
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        const vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        const vint32m1_t vshift = __riscv_vsra_vx_i32m1(vv, 1, vl);
        const vint32m1_t vbits1 = __riscv_vand_vx_i32m1(vv, 1, vl);
        const vbool32_t modd = __riscv_vmsne_vx_i32m1_b32(vbits1, 0, vl);
        const vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        const vbool32_t mnegodd = __riscv_vmand_mm_b32(mneg, modd, vl);
        const vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero_i, 1, mnegodd, vl);
        const vint32m1_t vdiv2 = __riscv_vadd_vv_i32m1(vshift, vinc, vl);
        const vint32m1_t vdelta = __riscv_vmerge_vvm_i32m1(vv, vdiv2, modd, vl);

        const vint32m1_t vsign = __riscv_vsra_vx_i32m1(vv, 31, vl);
        const vint32m1_t vx = __riscv_vxor_vv_i32m1(vv, vsign, vl);
        const vint32m1_t vabs_i = __riscv_vsub_vv_i32m1(vx, vsign, vl);
        const vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i);

        vuint32m1_t vdigits = __riscv_vmv_v_x_u32m1(1U, vl);
        const vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0U, vl);

        vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10U, vl);
        vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000U, vl);
        inc = __riscv_vmerge_vxm_u32m1(vzero_u, 1U, m, vl);
        vdigits = __riscv_vadd_vv_u32m1(vdigits, inc, vl);

        vuint32m1_t vb = __riscv_vsub_vx_u32m1(vdigits, 1U, vl);
        const uint32_t bcap = (uint32_t)(bin_count - 1);
        const vbool32_t mcap = __riscv_vmsgeu_vx_u32m1_b32(vb, (uint32_t)bin_count, vl);
        vb = __riscv_vmerge_vxm_u32m1(vb, bcap, mcap, vl);

        for (int k = 0; k < active_bins; ++k) {
            const vbool32_t mk = __riscv_vmseq_vx_u32m1_b32(vb, (uint32_t)k, vl);
            const size_t mcnt = (size_t)__riscv_vcpop_m_b32(mk, vl);
            if (mcnt == 0) {
                continue;
            }

            const vint32m1_t vpacked = __riscv_vcompress_vm_i32m1(vdelta, mk, vl);
            vint32m1_t scan = vpacked;
            const vint32m1_t vzero_m = __riscv_vmv_v_x_i32m1(0, mcnt);
            for (size_t off = 1; off < mcnt; off <<= 1) {
                const vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero_m, scan, off, mcnt);
                scan = __riscv_vadd_vv_i32m1(scan, shifted, mcnt);
            }

            const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(scan, vzero_m, mcnt);
            const int sum_prefix = __riscv_vmv_x_s_i32m1_i32(red);

            const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(scan, mcnt - 1, mcnt);
            const int sum_d = __riscv_vmv_x_s_i32m1_i32(vlast);

            total += local_bins[k] * (int)mcnt + sum_prefix;
            local_bins[k] += sum_d;
        }

        i += (int)vl;
    }

    for (int k = 0; k < active_bins; ++k) {
        bins[k] = local_bins[k];
    }

    return total;
}
