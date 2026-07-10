/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4071
 * Dataset record id: teacher::codenet_9d01ae31ba51f62b_variant_a::grounded_direct_v1
 * sample_id: codenet_9d01ae31ba51f62b_variant_a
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
int windowed_mod_product(const int *arr, int n, int start, int step, int span, int mod, int bias) {
    if (arr == 0 || n <= 0 || step == 0 || span <= 0 || mod <= 1) {
        return 0;
    }

    int acc = 1 % mod;
    int used = 0;

    for (int t = 0; t < span; ++t) {
        int idx = start + t * step;
        if (idx < 0 || idx >= n) {
            continue;
        }

        int v = arr[idx] + bias;
        if ((t & 1) == 0) {
            if (v < 0) {
                v = -v;
            }
        } else if (v > mod) {
            v = mod + (v - mod) / 2;
        }

        int term = v % mod;
        if (term < 0) {
            term += mod;
        }
        if (term == 0) {
            term = 1;
        }

        acc = (int)((long long)acc * (long long)term % mod);
        used++;
    }

    return used == 0 ? 0 : acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int windowed_mod_product(const int *arr, int n, int start, int step, int span, int mod, int bias)
{
    if (arr == 0 || n <= 0 || step == 0 || span <= 0 || mod <= 1) {
        return 0;
    }

    int first = -1;
    for (int t = 0; t < span; ++t) {
        long long idx_ll = (long long)start + (long long)t * (long long)step;
        if (idx_ll >= 0 && idx_ll < (long long)n) {
            first = t;
            break;
        }
    }
    if (first < 0) {
        return 0;
    }

    int last = -1;
    for (int t = span - 1; t >= first; --t) {
        long long idx_ll = (long long)start + (long long)t * (long long)step;
        if (idx_ll >= 0 && idx_ll < (long long)n) {
            last = t;
            break;
        }
    }

    int used = last - first + 1;
    if (used <= 0) {
        return 0;
    }

    const ptrdiff_t step2 = (ptrdiff_t)step * 2;
    const ptrdiff_t byte_stride2 = step2 * (ptrdiff_t)sizeof(int);
    const int64_t mod64 = (int64_t)mod;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)used);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vprod = __riscv_vmv_v_x_i64m2((int64_t)(1 % mod), vlmax);

    int first_even = (first & 1) ? (first + 1) : first;
    if (first_even <= last) {
        int count_even = ((last - first_even) >> 1) + 1;
        long long idx0_ll = (long long)start + (long long)first_even * (long long)step;

        for (int i = 0; i < count_even; i += (int)vlmax) {
            int remaining = count_even - i;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const int *base = arr + (ptrdiff_t)idx0_ll + (ptrdiff_t)i * step2;
            vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)base, byte_stride2, vlmax);
            vint32m1_t vv = __riscv_vadd_vx_i32m1(vs, bias, vlmax);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vlmax);
            vv = __riscv_vxor_vv_i32m1(vv, sign, vlmax);
            vv = __riscv_vsub_vv_i32m1(vv, sign, vlmax);

            vint32m1_t vterm = __riscv_vrem_vx_i32m1(vv, mod, vlmax);
            vint32m1_t neg = __riscv_vsra_vx_i32m1(vterm, 31, vlmax);
            vint32m1_t addm = __riscv_vand_vx_i32m1(neg, mod, vlmax);
            vterm = __riscv_vadd_vv_i32m1(vterm, addm, vlmax);
            vterm = __riscv_vmax_vx_i32m1(vterm, 1, vlmax);

            vint64m2_t vterm64 = __riscv_vsext_vf2_i64m2(vterm, vlmax);
            vprod = __riscv_vmul_vv_i64m2_m(m, vprod, vterm64, vlmax);
            vprod = __riscv_vrem_vx_i64m2(vprod, mod64, vlmax);
        }
    }

    int first_odd = (first & 1) ? first : (first + 1);
    if (first_odd <= last) {
        int count_odd = ((last - first_odd) >> 1) + 1;
        long long idx0_ll = (long long)start + (long long)first_odd * (long long)step;

        for (int i = 0; i < count_odd; i += (int)vlmax) {
            int remaining = count_odd - i;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

            const int *base = arr + (ptrdiff_t)idx0_ll + (ptrdiff_t)i * step2;
            vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m, (const int32_t *)base, byte_stride2, vlmax);
            vint32m1_t vv = __riscv_vadd_vx_i32m1(vs, bias, vlmax);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, mod, vlmax);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(vv, mod, vlmax);
            diff = __riscv_vsra_vx_i32m1(diff, 1, vlmax);
            vint32m1_t vv_adj = __riscv_vadd_vx_i32m1(diff, mod, vlmax);
            vint32m1_t delta = __riscv_vsub_vv_i32m1(vv_adj, vv, vlmax);
            vv = __riscv_vadd_vv_i32m1_m(m_gt, vv, delta, vlmax);

            vint32m1_t vterm = __riscv_vrem_vx_i32m1(vv, mod, vlmax);
            vint32m1_t neg = __riscv_vsra_vx_i32m1(vterm, 31, vlmax);
            vint32m1_t addm = __riscv_vand_vx_i32m1(neg, mod, vlmax);
            vterm = __riscv_vadd_vv_i32m1(vterm, addm, vlmax);
            vterm = __riscv_vmax_vx_i32m1(vterm, 1, vlmax);

            vint64m2_t vterm64 = __riscv_vsext_vf2_i64m2(vterm, vlmax);
            vprod = __riscv_vmul_vv_i64m2_m(m, vprod, vterm64, vlmax);
            vprod = __riscv_vrem_vx_i64m2(vprod, mod64, vlmax);
        }
    }

    for (size_t offset = 1; offset < vlmax; offset <<= 1) {
        vint64m2_t vshift = __riscv_vslidedown_vx_i64m2(vprod, offset, vlmax);

        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)(vlmax - offset), vlmax);
        vuint32m1_t bits = __riscv_vand_vx_u32m1(vid, (uint32_t)((offset << 1) - 1), vlmax);
        vbool32_t m_align = __riscv_vmseq_vx_u32m1_b32(bits, 0, vlmax);
        vbool32_t m_red = __riscv_vmand_mm_b32(m_valid, m_align, vlmax);

        vprod = __riscv_vmul_vv_i64m2_m(m_red, vprod, vshift, vlmax);
        vprod = __riscv_vrem_vx_i64m2(vprod, mod64, vlmax);
    }

    int64_t tmp[vlmax];
    __riscv_vse64_v_i64m2(tmp, vprod, vlmax);

    return used == 0 ? 0 : (int)tmp[0];
}
