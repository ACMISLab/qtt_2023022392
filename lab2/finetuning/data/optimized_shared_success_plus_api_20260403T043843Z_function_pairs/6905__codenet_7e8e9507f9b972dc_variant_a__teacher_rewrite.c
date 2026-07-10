/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6905
 * Dataset record id: teacher::codenet_7e8e9507f9b972dc_variant_a::grounded_direct_v1
 * sample_id: codenet_7e8e9507f9b972dc_variant_a
 * split: val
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
int stride_prime_reduce(const int *arr, int length, int stride, int *prime_mask, int *prime_total)
{
    int sum = 0;
    int count = 0;

    if (!arr || !prime_mask || !prime_total || length <= 0 || stride <= 0) {
        if (prime_total) {
            *prime_total = 0;
        }
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        const int *p = arr + i * stride;
        int v = *p;
        int is_prime = 1;

        if (v < 2) {
            is_prime = 0;
        } else if (v == 2) {
            is_prime = 1;
        } else if ((v & 1) == 0) {
            is_prime = 0;
        } else {
            for (int d = 3; d <= v / d; d += 2) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        prime_mask[i] = is_prime;
        if (is_prime) {
            sum += v;
            count += 1;
        } else if ((i & 1) == 1) {
            sum -= (v & 7);
        }
    }

    *prime_total = count;
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_prime_reduce(const int *arr, int length, int stride, int *prime_mask, int *prime_total)
{
    if (!arr || !prime_mask || !prime_total || length <= 0 || stride <= 0) {
        if (prime_total) {
            *prime_total = 0;
        }
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int *p = arr;
    int i = 0;
    while (i < length) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        const vbool32_t m_idx_odd = __riscv_vmseq_vx_u32m1_b32(vpar, 1u, vl);

        const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);
        const vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(v, 2, vl);
        const vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
        const vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vlsb, 1, vl);

        vbool32_t m_work = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);

        for (int d = 3;; d += 2) {
            const int dd = d * d;
            const vbool32_t m_ge_dd = __riscv_vmsge_vx_i32m1_b32(v, dd, vl);
            const vbool32_t m_need = __riscv_vmand_mm_b32(m_work, m_ge_dd, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            const vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            const vbool32_t m_div = __riscv_vmand_mm_b32(m_div0, m_need, vl);
            const vbool32_t m_not_div = __riscv_vmnot_m_b32(m_div, vl);
            m_work = __riscv_vmand_mm_b32(m_work, m_not_div, vl);
        }

        const vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_work, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vpm = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime_mask + i), vpm, vl);

        vacc = __riscv_vadd_vv_i32m1_m(m_prime, vacc, v, vl);
        vcnt = __riscv_vadd_vx_i32m1_m(m_prime, vcnt, 1, vl);

        const vbool32_t m_not_prime = __riscv_vmnot_m_b32(m_prime, vl);
        const vbool32_t m_np_odd = __riscv_vmand_mm_b32(m_not_prime, m_idx_odd, vl);
        const vint32m1_t vlow = __riscv_vand_vx_i32m1(v, 7, vl);
        vacc = __riscv_vsub_vv_i32m1_m(m_np_odd, vacc, vlow, vl);

        p += (ptrdiff_t)vl * (ptrdiff_t)stride;
        i += (int)vl;
    }

    const vint32m1_t vzero_init = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero_init, vlmax);
    const vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_init, vlmax);

    *prime_total = __riscv_vmv_x_s_i32m1_i32(vtot);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
