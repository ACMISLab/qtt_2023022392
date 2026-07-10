/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6463
 * Dataset record id: teacher::codenet_1592460cc4dd5c3d_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1592460cc4dd5c3d_variant_a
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
int mark_stride_primes(const int *values, int n, int stride, unsigned char *is_prime) {
    if (!values || !is_prime || n <= 0 || stride <= 0) {
        return 0;
    }

    int prime_count = 0;
    for (int idx = 0; idx < n; idx += stride) {
        int x = *(values + idx);
        int prime = 1;

        if (x < 2) {
            prime = 0;
        } else if (x != 2 && (x % 2) == 0) {
            prime = 0;
        } else {
            for (int d = 3; (long long)d * d <= x; d += 2) {
                if ((x % d) == 0) {
                    prime = 0;
                    break;
                }
            }
        }

        *(is_prime + idx) = (unsigned char)prime;
        prime_count += prime;
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_primes(const int *values, int n, int stride, unsigned char *is_prime)
{
    if (!values || !is_prime || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = (int)((((long long)n) - 1) / (long long)stride + 1);
    ptrdiff_t value_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t out_bstride = (ptrdiff_t)stride;

    size_t vl = __riscv_vsetvl_e32m4((size_t)count);
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vint32m4_t vcount = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);

    for (int base_rank = 0; base_rank < count; base_rank += (int)vl) {
        vuint32m4_t vrank = __riscv_vadd_vx_u32m4(vid, (uint32_t)base_rank, vl);
        vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vrank, (uint32_t)count, vl);

        const int32_t *base_val = (const int32_t *)(values + (ptrdiff_t)base_rank * (ptrdiff_t)stride);
        vint32m4_t vx = __riscv_vlse32_v_i32m4_m(m_active, base_val, value_bstride, vl);
        vx = __riscv_vmerge_vvm_i32m4(vzero, vx, m_active, vl);

        vbool8_t m_lt2 = __riscv_vmslt_vx_i32m4_b8(vx, 2, vl);
        vbool8_t m_ge2 = __riscv_vmnot_m_b8(m_lt2, vl);
        vbool8_t m_prime = __riscv_vmand_mm_b8(m_active, m_ge2, vl);

        vint32m4_t vx_and1 = __riscv_vand_vx_i32m4(vx, 1, vl);
        vbool8_t m_even = __riscv_vmseq_vx_i32m4_b8(vx_and1, 0, vl);
        vbool8_t m_eq2 = __riscv_vmseq_vx_i32m4_b8(vx, 2, vl);
        vbool8_t m_not2 = __riscv_vmnot_m_b8(m_eq2, vl);
        vbool8_t m_even_not2 = __riscv_vmand_mm_b8(m_even, m_not2, vl);
        vbool8_t m_drop = __riscv_vmand_mm_b8(m_prime, m_even_not2, vl);
        m_prime = __riscv_vmand_mm_b8(m_prime, __riscv_vmnot_m_b8(m_drop, vl), vl);

        vint32m4_t vx_pos = __riscv_vmerge_vvm_i32m4(vzero, vx, m_prime, vl);
        vint32m1_t vmaxv = __riscv_vredmax_vs_i32m4_i32m1(vx_pos, __riscv_vmv_v_x_i32m1(0, 1), vl);
        int max_x = __riscv_vmv_x_s_i32m1_i32(vmaxv);
        int max_d = (max_x >= 9) ? (int)sqrt((double)max_x) : 1;

        for (int d = 3; d <= max_d; d += 2) {
            int d2 = d * d;
            vbool8_t m_lt_d2 = __riscv_vmslt_vx_i32m4_b8(vx, d2, vl);
            vbool8_t m_ge_d2 = __riscv_vmnot_m_b8(m_lt_d2, vl);
            vbool8_t m_need = __riscv_vmand_mm_b8(m_prime, m_ge_d2, vl);

            vint32m4_t vrem = __riscv_vrem_vx_i32m4(vx, d, vl);
            vbool8_t m_div0 = __riscv_vmseq_vx_i32m4_b8(vrem, 0, vl);
            vbool8_t m_comp = __riscv_vmand_mm_b8(m_need, m_div0, vl);
            m_prime = __riscv_vmand_mm_b8(m_prime, __riscv_vmnot_m_b8(m_comp, vl), vl);
        }

        vcount = __riscv_vadd_vv_i32m4(vcount, __riscv_vmerge_vxm_i32m4(vzero, 1, m_prime, vl), vl);

        vuint8m1_t vout = __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, m_prime, vl);
        unsigned char *base_out = is_prime + (ptrdiff_t)base_rank * (ptrdiff_t)stride;
        __riscv_vsse8_v_u8m1_m(m_active, base_out, out_bstride, vout, vl);
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, 1), vl);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
