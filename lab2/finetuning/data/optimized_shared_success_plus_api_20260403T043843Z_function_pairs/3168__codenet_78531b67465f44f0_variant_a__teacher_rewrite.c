/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3168
 * Dataset record id: teacher::codenet_78531b67465f44f0_variant_a::grounded_direct_v1
 * sample_id: codenet_78531b67465f44f0_variant_a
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
int prime_stride_reduce(const int *arr, int *flags, int n, int stride, int min_value, long long *sum_out) {
    if (arr == 0 || flags == 0 || sum_out == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    long long sum = 0;
    int kept = 0;

    for (int i = 0; i < n; ++i) {
        flags[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int x = arr[i];
        int is_prime = 1;

        if (x <= 1) {
            is_prime = 0;
        } else if (x > 3) {
            if (x % 2 == 0 || x % 3 == 0) {
                is_prime = 0;
            } else {
                for (int d = 5; (long long)d * (long long)d <= (long long)x; d += 6) {
                    if (x % d == 0 || x % (d + 2) == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
        }

        if (is_prime && x >= min_value) {
            flags[i] = 1;
            sum += x;
            kept += 1;
        }
    }

    *sum_out = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_reduce(const int *arr, int *flags, int n, int stride, int min_value, long long *sum_out)
{
    if (arr == 0 || flags == 0 || sum_out == 0 || n < 0 || stride <= 0) {
        return -1;
    }

    const size_t nsz = (size_t)n;

    size_t j = 0;
    while (j < nsz) {
        size_t vl = __riscv_vsetvl_e32m1(nsz - j);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + j), vzero, vl);
        j += vl;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t i = 0;
    while (i < nsz) {
        size_t remaining_steps = (nsz - i + (size_t)stride - 1) / (size_t)stride;
        size_t vl = __riscv_vsetvl_e32m1(remaining_steps);

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(arr + i), byte_stride, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_eq3 = __riscv_vmseq_vx_i32m1_b32(vx, 3, vl);
        vbool32_t m_small = __riscv_vmor_mm_b32(m_eq2, m_eq3, vl);

        vbool32_t m_gt3 = __riscv_vmsgt_vx_i32m1_b32(vx, 3, vl);
        vbool32_t m_cand = m_gt3;
        if (__riscv_vfirst_m_b32(m_cand, vl) >= 0) {
            vint32m1_t vx_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vx_and1, 0, vl);
            vint32m1_t vr3 = __riscv_vrem_vx_i32m1(vx, 3, vl);
            vbool32_t m_div3 = __riscv_vmseq_vx_i32m1_b32(vr3, 0, vl);
            vbool32_t m_bad = __riscv_vmor_mm_b32(m_even, m_div3, vl);
            vbool32_t m_good = __riscv_vmnot_m_b32(m_bad, vl);
            m_cand = __riscv_vmand_mm_b32(m_cand, m_good, vl);

            for (int d = 5; ; d += 6) {
                int64_t dd = (int64_t)d * (int64_t)d;
                if (dd > (int64_t)INT32_MAX) {
                    break;
                }

                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, (int)dd, vl);
                vbool32_t m_need = __riscv_vmand_mm_b32(m_cand, m_ge, vl);
                if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                    break;
                }

                vint32m1_t vr1 = __riscv_vrem_vx_i32m1(vx, d, vl);
                vint32m1_t vr2 = __riscv_vrem_vx_i32m1(vx, d + 2, vl);

                vbool32_t m_div1 = __riscv_vmseq_vx_i32m1_b32(vr1, 0, vl);
                vbool32_t m_div2 = __riscv_vmseq_vx_i32m1_b32(vr2, 0, vl);
                vbool32_t m_div = __riscv_vmor_mm_b32(m_div1, m_div2, vl);

                vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div, vl);
                vbool32_t m_ncomp = __riscv_vmnot_m_b32(m_comp, vl);
                m_cand = __riscv_vmand_mm_b32(m_cand, m_ncomp, vl);
            }
        }

        vbool32_t m_prime = __riscv_vmor_mm_b32(m_small, m_cand, vl);
        vbool32_t m_ge_min = __riscv_vmsge_vx_i32m1_b32(vx, min_value, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_prime, m_ge_min, vl);

        vint32m1_t vf = __riscv_vmv_v_x_i32m1(0, vl);
        vf = __riscv_vadd_vx_i32m1_m(m_keep, vf, 1, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(flags + i), byte_stride, vf, vl);

        vint32m1_t vcnt_add = __riscv_vmv_v_x_i32m1(0, vl);
        vcnt_add = __riscv_vadd_vx_i32m1_m(m_keep, vcnt_add, 1, vl);

        vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
        vbool32_t m_nkeep = __riscv_vmnot_m_b32(m_keep, vl);
        vint64m2_t vsum_add = __riscv_vmerge_vxm_i64m2(vx64, 0, m_nkeep, vl);

        if (vl == vlmax) {
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vcnt_add, vlmax);
            vsum = __riscv_vadd_vv_i64m2(vsum, vsum_add, vlmax);
        } else {
            vcnt = __riscv_vadd_vv_i32m1_tu(vcnt, vcnt, vcnt_add, vl);
            vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vsum_add, vl);
        }

        i += vl * (size_t)stride;
    }

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vredcnt = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero32, vlmax);
    const int kept = (int)__riscv_vmv_x_s_i32m1_i32(vredcnt);

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vredsum = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax);
    const long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vredsum);

    *sum_out = sum;
    return kept;
}
