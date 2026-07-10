/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2588
 * Dataset record id: teacher::codenet_5de63314d4eb46a5_variant_a::grounded_direct_v1
 * sample_id: codenet_5de63314d4eb46a5_variant_a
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
int build_strided_bit_signatures(const unsigned int *src, int n, int stride, unsigned int max_bits, unsigned int *sig, unsigned long *selected_sum)
{
    int idx = 0;
    int selected = 0;
    unsigned long sum = 0;

    if (selected_sum != 0) {
        *selected_sum = 0;
    }
    if (src == 0 || sig == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (idx < n) {
        const unsigned int *p = src + (long)idx * stride;
        unsigned int x = *p;
        unsigned int bit_pos = 0;
        unsigned int score = 0;

        while (x != 0u && bit_pos < max_bits) {
            unsigned int bit = x % 2u;
            if (bit != 0u) {
                score += (bit_pos + 1u) * (bit_pos + 2u);
            } else if ((bit_pos & 1u) != 0u && score > bit_pos) {
                score -= bit_pos;
            }
            x /= 2u;
            bit_pos++;
        }

        sig[idx] = score;
        if (score >= max_bits) {
            sum += score;
            selected++;
        }
        idx++;
    }

    *selected_sum = sum;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_bit_signatures(const unsigned int *src, int n, int stride, unsigned int max_bits, unsigned int *sig, unsigned long *selected_sum)
{
    int idx = 0;
    int selected = 0;
    unsigned long sum = 0;

    if (selected_sum != 0) {
        *selected_sum = 0;
    }
    if (src == 0 || sig == 0 || selected_sum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

        unsigned int limit = max_bits;
        if (limit > 32u) {
            limit = 32u;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vcount_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (idx < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

            vint32m1_t vsrc_s = __riscv_vlse32_v_i32m1((const int32_t *)(src + (long)idx * stride), byte_stride, vl);
            vuint32m1_t vx = __riscv_vreinterpret_v_i32m1_u32m1(vsrc_s);
            vuint32m1_t vscore = __riscv_vmv_v_x_u32m1(0, vl);

            for (unsigned int bit_pos = 0; bit_pos < limit; ++bit_pos) {
                vbool32_t m_active = __riscv_vmsne_vx_u32m1_b32(vx, 0u, vl);

                vuint32m1_t vbit = __riscv_vand_vx_u32m1(vx, 1u, vl);
                vbool32_t m_one = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);

                unsigned int addc = (bit_pos + 1u) * (bit_pos + 2u);
                vscore = __riscv_vadd_vx_u32m1_m(m_one, vscore, addc, vl);

                if (bit_pos & 1u) {
                    vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(vbit, 0u, vl);
                    vbool32_t m_zero_active = __riscv_vmand_mm_b32(m_zero, m_active, vl);
                    vbool32_t m_gt = __riscv_vmsgtu_vx_u32m1_b32(vscore, bit_pos, vl);
                    vbool32_t m_sub = __riscv_vmand_mm_b32(m_zero_active, m_gt, vl);
                    vscore = __riscv_vsub_vx_u32m1_m(m_sub, vscore, bit_pos, vl);
                }

                vx = __riscv_vsrl_vx_u32m1(vx, 1, vl);
            }

            __riscv_vse32_v_u32m1(sig + idx, vscore, vl);

            vbool32_t m_sel = __riscv_vmsgeu_vx_u32m1_b32(vscore, max_bits, vl);
            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t vone64 = __riscv_vmv_v_x_i64m2(1, vl);

            vint32m1_t vscore_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vscore);
            vint64m2_t vscore64 = __riscv_vwmul_vx_i64m2(vscore_i32, 1, vl);

            vint64m2_t vscore_sel64 = __riscv_vmerge_vvm_i64m2(vzero64, vscore64, m_sel, vl);
            vint64m2_t vcount_inc = __riscv_vmerge_vvm_i64m2(vzero64, vone64, m_sel, vl);

            vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vscore_sel64, vl);
            vcount_acc = __riscv_vadd_vv_i64m2(vcount_acc, vcount_inc, vl);

            idx += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
        long long sum_ll =
            __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vinit, vlmax));
        long long count_ll =
            __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vcount_acc, vinit, vlmax));

        sum = (unsigned long)sum_ll;
        selected = (int)count_ll;
    }

    *selected_sum = sum;
    return selected;
}
