/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4255
 * Dataset record id: teacher::codenet_a37118755615530e_variant_a::grounded_direct_v1
 * sample_id: codenet_a37118755615530e_variant_a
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
long long stride_prune_reduce(const int *input, int *scratch, unsigned char *keep, int n, int max_step, int tolerance) {
    if (n <= 0 || max_step <= 0) {
        return 0;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n; ++i) {
        scratch[i] = input[i];
        keep[i] = 1;
    }
    keep[0] = 0;

    for (int step = 1; step <= max_step; ++step) {
        if (!keep[step]) {
            continue;
        }

        int ref = scratch[step];
        for (int idx = step + step; idx < n; idx += step) {
            int *cell = scratch + idx;
            int diff = *cell - ref;
            if (diff > tolerance || diff < -tolerance) {
                keep[idx] = 0;
            } else if (keep[idx]) {
                *cell = (*cell + ref) / 2;
            }
        }

        int jump = step * 2;
        for (int idx = jump; idx < n; idx += jump) {
            if (keep[idx] && scratch[idx] < ref) {
                scratch[idx] += (ref - scratch[idx]) / 3;
            }
        }
    }

    long long total = 0;
    for (int i = 1; i < n; ++i) {
        if (keep[i]) {
            total += scratch[i];
        } else {
            scratch[i] = scratch[i - 1];
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

long long stride_prune_reduce(const int *input, int *scratch, unsigned char *keep, int n, int max_step,
                              int tolerance)
{
    if (n <= 0 || max_step <= 0) {
        return 0;
    }
    if (max_step > n - 1) {
        max_step = n - 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vin = __riscv_vle32_v_i32m4(input + i, vl);
        __riscv_vse32_v_i32m4(scratch + i, vin, vl);

        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)keep + i, vone, vl);
        i += (int)vl;
    }
    keep[0] = 0;

    for (int step = 1; step <= max_step; ++step) {
        if (!keep[step]) {
            continue;
        }

        int ref = scratch[step];
        const int neg_tol = -tolerance;
        int idx = step + step;
        ptrdiff_t cell_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
        ptrdiff_t keep_stride = (ptrdiff_t)step;

        while (idx < n) {
            int remaining = ((n - 1 - idx) / step) + 1;
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);

            vint32m4_t vcells = __riscv_vlse32_v_i32m4(scratch + idx, cell_stride, vl);
            vuint8m1_t vkeep = __riscv_vlse8_v_u8m1((const uint8_t *)keep + idx, keep_stride, vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(vkeep, 0, vl);

            vint32m4_t vdiff = __riscv_vsub_vx_i32m4(vcells, ref, vl);
            vbool8_t m_hi = __riscv_vmsgt_vx_i32m4_b8(vdiff, tolerance, vl);
            vbool8_t m_lo = __riscv_vmslt_vx_i32m4_b8(vdiff, neg_tol, vl);
            vbool8_t m_bad = __riscv_vmor_mm_b8(m_hi, m_lo, vl);

            vkeep = __riscv_vmerge_vxm_u8m1(vkeep, (uint8_t)0, m_bad, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)keep + idx, keep_stride, vkeep, vl);

            vbool8_t m_update = __riscv_vmand_mm_b8(m_keep, __riscv_vmnot_m_b8(m_bad, vl), vl);
            if (__riscv_vcpop_m_b8(m_update, vl) != 0) {
                vint32m4_t vsum = __riscv_vadd_vx_i32m4(vcells, ref, vl);
                vint32m4_t shifted = __riscv_vsra_vx_i32m4(vsum, 1, vl);
                vint32m4_t sign = __riscv_vsra_vx_i32m4(vsum, 31, vl);
                vint32m4_t odd = __riscv_vand_vx_i32m4(vsum, 1, vl);
                vint32m4_t corr = __riscv_vand_vv_i32m4(sign, odd, vl);
                vint32m4_t avg = __riscv_vadd_vv_i32m4(shifted, corr, vl);
                vcells = __riscv_vmerge_vvm_i32m4(vcells, avg, m_update, vl);
                __riscv_vsse32_v_i32m4(scratch + idx, cell_stride, vcells, vl);
            }

            idx += (int)vl * step;
        }

        int jump = step * 2;
        idx = jump;
        cell_stride = (ptrdiff_t)jump * (ptrdiff_t)sizeof(int);
        keep_stride = (ptrdiff_t)jump;

        while (idx < n) {
            int remaining = ((n - 1 - idx) / jump) + 1;
            size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);

            vint32m4_t vcells = __riscv_vlse32_v_i32m4(scratch + idx, cell_stride, vl);
            vuint8m1_t vkeep = __riscv_vlse8_v_u8m1((const uint8_t *)keep + idx, keep_stride, vl);
            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(vkeep, 0, vl);
            vbool8_t m_lt = __riscv_vmslt_vx_i32m4_b8(vcells, ref, vl);
            vbool8_t m_update = __riscv_vmand_mm_b8(m_keep, m_lt, vl);

            if (__riscv_vcpop_m_b8(m_update, vl) != 0) {
                vint32m4_t delta = __riscv_vrsub_vx_i32m4(vcells, ref, vl);
                vint32m4_t add = __riscv_vdiv_vx_i32m4(delta, 3, vl);
                vint32m4_t vnew = __riscv_vadd_vv_i32m4(vcells, add, vl);
                vcells = __riscv_vmerge_vvm_i32m4(vcells, vnew, m_update, vl);
                __riscv_vsse32_v_i32m4(scratch + idx, cell_stride, vcells, vl);
            }

            idx += (int)vl * jump;
        }
    }

    long long total = 0;
    if (n > 1) {
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)-1);
        vint64m8_t vacc = __riscv_vmv_v_x_i64m8(0, vlmax);

        for (int k = 1; k < n;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - k));
            vint32m4_t vs = __riscv_vle32_v_i32m4(scratch + k, vl);
            vuint8m1_t vk = __riscv_vle8_v_u8m1((const uint8_t *)keep + k, vl);
            vbool8_t m = __riscv_vmsne_vx_u8m1_b8(vk, 0, vl);

            vint64m8_t v64 = __riscv_vwcvt_x_x_v_i64m8(vs, vl);
            vint64m8_t vzero = __riscv_vmv_v_x_i64m8(0, vl);
            v64 = __riscv_vmerge_vvm_i64m8(vzero, v64, m, vl);
            vacc = __riscv_vadd_vv_i64m8(vacc, v64, vl);
            k += (int)vl;
        }

        vint64m1_t red =
            __riscv_vredsum_vs_i64m8_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        total = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    for (int k = 1; k < n; ++k) {
        if (!keep[k]) {
            scratch[k] = scratch[k - 1];
        }
    }

    return total;
}
