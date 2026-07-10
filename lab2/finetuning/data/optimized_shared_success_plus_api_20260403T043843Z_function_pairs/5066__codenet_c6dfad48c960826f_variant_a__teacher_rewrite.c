/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5066
 * Dataset record id: teacher::codenet_c6dfad48c960826f_variant_a::grounded_direct_v1
 * sample_id: codenet_c6dfad48c960826f_variant_a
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
int mark_stride_primes_and_reduce(const int *values, int n, int stride, int *marks) {
    int acc = 0;

    if (!values || !marks || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        marks[i] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int v = *(values + i);
        int is_prime = (v >= 2);

        if (is_prime && v > 2 && (v & 1) == 0) {
            is_prime = 0;
        }

        if (is_prime && v > 3) {
            for (int d = 3; d <= v / d; d += 2) {
                if (d != 5 && d % 5 == 0) {
                    continue;
                }
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        *(marks + i) = is_prime;
        if (is_prime) {
            acc += v;
        } else if (v > 0) {
            acc -= (v % 7);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_primes_and_reduce(const int *values, int n, int stride, int *marks)
{
    if (!values || !marks || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(marks + i, zeros, vl);
        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vstep = __riscv_vmul_vx_u32m1(vid, (unsigned)stride, vl);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (int i = 0; i < n; i += stride * (int)vl) {
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vstep, (unsigned)i, vl);
        vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vind, (unsigned)n, vl);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vind, 2, vl);

        vint32m1_t v = __riscv_vluxei32_v_i32m1_m(m_in, values, voff, vl);

        vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(v, 2, vl);
        m_prime = __riscv_vmand_mm_b32(m_in, m_prime, vl);

        vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(v, 2, vl);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
        vbool32_t m_even_gt2 = __riscv_vmand_mm_b32(m_gt2, m_even, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_even_gt2, vl), vl);

        vbool32_t m_loop = __riscv_vmand_mm_b32(m_prime, __riscv_vmsgt_vx_i32m1_b32(v, 3, vl), vl);
        for (int d = 3;; d += 2) {
            if (d != 5 && (d % 5) == 0) {
                continue;
            }

            int dd = d * d;
            vbool32_t m_need =
                __riscv_vmand_mm_b32(m_loop, __riscv_vmsge_vx_i32m1_b32(v, dd, vl), vl);
            if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vl);

            vbool32_t m_keep = __riscv_vmnot_m_b32(m_comp, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
            m_loop = __riscv_vmand_mm_b32(m_loop, m_keep, vl);
        }

        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsuxei32_v_i32m1_m(m_prime, (int32_t *)marks, voff, vones, vl);

        vacc = __riscv_vadd_vv_i32m1_m(m_prime, vacc, v, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
        vbool32_t m_sub = __riscv_vmand_mm_b32(m_in, __riscv_vmnot_m_b32(m_prime, vl), vl);
        m_sub = __riscv_vmand_mm_b32(m_sub, m_pos, vl);
        if (__riscv_vfirst_m_b32(m_sub, vl) >= 0) {
            vint32m1_t vrem7 = __riscv_vrem_vx_i32m1(v, 7, vl);
            vacc = __riscv_vsub_vv_i32m1_m(m_sub, vacc, vrem7, vl);
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
