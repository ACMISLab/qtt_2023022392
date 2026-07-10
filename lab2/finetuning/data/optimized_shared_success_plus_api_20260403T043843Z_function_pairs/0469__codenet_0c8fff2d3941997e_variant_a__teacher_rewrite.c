/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0469
 * Dataset record id: teacher::codenet_0c8fff2d3941997e_variant_a::grounded_direct_v1
 * sample_id: codenet_0c8fff2d3941997e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reverse_stride_filter_sum(const int *src, int *dst, int n, int stride, int gate)
{
    const int int_max = 2147483647;
    const int int_min = (-2147483647 - 1);
    long long sum = 0;
    int i = 0;

    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int x = *(src + i * stride);
        int t = x;
        int rev = 0;
        int ok = 1;

        while (t != 0) {
            int d = t % 10;
            t /= 10;
            long long next = (long long)rev * 10 + d;

            if (next > int_max || next < int_min) {
                ok = 0;
                break;
            }
            rev = (int)next;
        }

        if (ok && rev >= gate) {
            dst[i] = rev;
            sum += rev;
        } else {
            dst[i] = x;
            sum += x;
        }

        i++;
    }

    if (sum > int_max) {
        return int_max;
    }
    if (sum < int_min) {
        return int_min;
    }
    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_filter_sum(const int *src, int *dst, int n, int stride, int gate)
{
    const int int_max = 2147483647;
    const int int_min = (-2147483647 - 1);
    long long sum = 0;
    int i = 0;

    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (long)i * stride, byte_stride, vl);

            vint32m1_t vt = vx;
            vint32m1_t vrev = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m_ok = __riscv_vmseq_vx_i32m1_b32(vrev, 0, vl);

            for (int iter = 0; iter < 10; ++iter) {
                vbool32_t m_active = __riscv_vmsne_vx_i32m1_b32(vt, 0, vl);
                vbool32_t m_work = __riscv_vmand_mm_b32(m_ok, m_active, vl);

                vint32m1_t vdig = __riscv_vrem_vx_i32m1(vt, 10, vl);
                vt = __riscv_vdiv_vx_i32m1(vt, 10, vl);

                vbool32_t m_rev_gt_maxd = __riscv_vmsgt_vx_i32m1_b32(vrev, 214748364, vl);
                vbool32_t m_rev_eq_maxd = __riscv_vmseq_vx_i32m1_b32(vrev, 214748364, vl);
                vbool32_t m_dig_gt7 = __riscv_vmsgt_vx_i32m1_b32(vdig, 7, vl);
                vbool32_t m_pos_edge = __riscv_vmand_mm_b32(m_rev_eq_maxd, m_dig_gt7, vl);
                vbool32_t m_over_pos = __riscv_vmor_mm_b32(m_rev_gt_maxd, m_pos_edge, vl);

                vbool32_t m_rev_lt_mind = __riscv_vmslt_vx_i32m1_b32(vrev, -214748364, vl);
                vbool32_t m_rev_eq_mind = __riscv_vmseq_vx_i32m1_b32(vrev, -214748364, vl);
                vbool32_t m_dig_lt8 = __riscv_vmslt_vx_i32m1_b32(vdig, -8, vl);
                vbool32_t m_neg_edge = __riscv_vmand_mm_b32(m_rev_eq_mind, m_dig_lt8, vl);
                vbool32_t m_over_neg = __riscv_vmor_mm_b32(m_rev_lt_mind, m_neg_edge, vl);

                vbool32_t m_over = __riscv_vmor_mm_b32(m_over_pos, m_over_neg, vl);
                m_over = __riscv_vmand_mm_b32(m_over, m_work, vl);

                vbool32_t m_not_over = __riscv_vmnot_m_b32(m_over, vl);
                vbool32_t m_update = __riscv_vmand_mm_b32(m_work, m_not_over, vl);
                m_ok = __riscv_vmand_mm_b32(m_ok, m_not_over, vl);

                vint32m1_t vnext = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vrev, 10, vl), vdig, vl);
                vrev = __riscv_vmerge_vvm_i32m1(vrev, vnext, m_update, vl);
            }

            vbool32_t m_ge_gate = __riscv_vmsge_vx_i32m1_b32(vrev, gate, vl);
            vbool32_t m_use_rev = __riscv_vmand_mm_b32(m_ok, m_ge_gate, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vx, vrev, m_use_rev, vl);
            __riscv_vse32_v_i32m1(dst + i, vout, vl);

            {
                vint64m2_t vout64 = __riscv_vwadd_vx_i64m2(vout, 0, vl);
                vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t s64 = __riscv_vredsum_vs_i64m2_i64m1(vout64, z64, vl);
                long tmp[1];
                __riscv_vse64_v_i64m1(tmp, s64, 1);
                sum += (long long)tmp[0];
            }

            i += (int)vl;
        }
    }

    if (sum > int_max) {
        return int_max;
    }
    if (sum < int_min) {
        return int_min;
    }
    return (int)sum;
}
