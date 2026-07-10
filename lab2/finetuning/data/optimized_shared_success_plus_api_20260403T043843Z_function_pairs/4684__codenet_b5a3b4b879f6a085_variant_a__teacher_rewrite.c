/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4684
 * Dataset record id: teacher::codenet_b5a3b4b879f6a085_variant_a::grounded_direct_v1
 * sample_id: codenet_b5a3b4b879f6a085_variant_a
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
int filter_and_reduce_stride(const int *src, int n, const int *blockers, int k, int stride, int *kept, int *scan)
{
    int kept_count = 0;
    int acc = 0;

    if (src == 0 || blockers == 0 || n <= 0 || stride <= 0 || k < 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        int value = *(src + i);
        int reject = 0;

        for (int j = 0; j < k; ++j) {
            int d = blockers[j];
            if (d != 0 && value % d == 0) {
                reject = 1;
                break;
            }
        }

        if (reject) {
            if (scan != 0) {
                scan[i / stride] = acc;
            }
            continue;
        }

        acc += value;
        if (kept != 0) {
            kept[kept_count] = value;
        }
        if (scan != 0) {
            scan[i / stride] = acc;
        }
        ++kept_count;
    }

    return kept_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_and_reduce_stride(const int *src, int n, const int *blockers, int k, int stride, int *kept, int *scan)
{
    int kept_count = 0;
    int acc = 0;

    if (src == 0 || blockers == 0 || n <= 0 || stride <= 0 || k < 0) {
        return 0;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int idx = 0; idx < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vsrc = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t reject = __riscv_vmclr_m_b32(vl);
        for (int j = 0; j < k; ++j) {
            int d = blockers[j];
            if (d == 0) {
                continue;
            }
            vint32m1_t rem = __riscv_vrem_vx_i32m1(vsrc, d, vl);
            vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
            reject = __riscv_vmor_mm_b32(reject, div0, vl);
        }
        vbool32_t accept = __riscv_vmnot_m_b32(reject, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        vint32m1_t vkeep = __riscv_vmerge_vvm_i32m1(vzero, vsrc, accept, vl);
        vint32m1_t vpref = vkeep;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vmv_v_x_i32m1(0, vl);
            vshift = __riscv_vslideup_vx_i32m1(vshift, vpref, off, vl);
            vpref = __riscv_vadd_vv_i32m1(vpref, vshift, vl);
        }

        vint32m1_t vscan = __riscv_vadd_vx_i32m1(vpref, acc, vl);
        if (scan != 0) {
            __riscv_vse32_v_i32m1((int32_t *)(scan + idx), vscan, vl);
        }

        vint32m1_t vacc1 = __riscv_vmerge_vvm_i32m1(vzero, vone, accept, vl);
        vint32m1_t vpcnt = vacc1;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vmv_v_x_i32m1(0, vl);
            vshift = __riscv_vslideup_vx_i32m1(vshift, vpcnt, off, vl);
            vpcnt = __riscv_vadd_vv_i32m1(vpcnt, vshift, vl);
        }

        if (kept != 0) {
            vint32m1_t vpos = __riscv_vadd_vx_i32m1(vpcnt, kept_count - 1, vl);
            vuint32m1_t vpos_u = __riscv_vreinterpret_v_i32m1_u32m1(vpos);
            vuint32m1_t voff = __riscv_vsll_vx_u32m1(vpos_u, 2, vl);
            __riscv_vsuxei32_v_i32m1_m(accept, (int32_t *)kept, voff, vsrc, vl);
        }

        vint32m1_t vlast_sum = __riscv_vslidedown_vx_i32m1(vpref, (long)(vl - 1), vl);
        acc += __riscv_vmv_x_s_i32m1_i32(vlast_sum);

        vint32m1_t vlast_cnt = __riscv_vslidedown_vx_i32m1(vpcnt, (long)(vl - 1), vl);
        kept_count += __riscv_vmv_x_s_i32m1_i32(vlast_cnt);

        idx += (int)vl;
    }

    return kept_count;
}
