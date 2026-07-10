/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5841
 * Dataset record id: teacher::codenet_f51579c8895a3931_simple_seed::grounded_direct_v1
 * sample_id: codenet_f51579c8895a3931_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_primes_simple(const int *values, int n)
{
    int count = 0;
    for (int idx = 0; idx < n; ++idx) {
        int x = values[idx];
        int odd_candidate = (x % 2 != 0);
        int is_two = (x == 2);
        int is_prime = (x > 1) && (odd_candidate || is_two);
        int has_divisor = 0;
        for (int d = 3; d * d <= x; d += 2) {
            has_divisor += (x % d == 0);
        }
        is_prime = is_prime && (has_divisor == 0);
        count += is_prime;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_simple(const int *values, int n)
{
    if (n <= 0) {
        return 0;
    }

    int max_x = 0;
    for (int i = 0; i < n; ++i) {
        int x = values[i];
        max_x = (x > max_x) ? x : max_x;
    }

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (int idx = 0; idx < n; idx += (int)vl) {
        const int rem = n - idx;
        const vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        const vint32m1_t vx =
            __riscv_vle32_v_i32m1_m(m_in, (const int32_t *)(values + idx), vl);

        const vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vx, 1, vl);
        const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);

        const vint32m1_t v_lsb = __riscv_vand_vx_i32m1(vx, 1, vl);
        const vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(v_lsb, 1, vl);
        const vbool32_t m_odd_cand =
            __riscv_vmand_mm_b32(m_in, __riscv_vmand_mm_b32(m_gt1, m_odd, vl), vl);

        vbool32_t m_composite = __riscv_vmsltu_vx_u32m1_b32(vid, 0, vl);
        if (max_x >= 9) {
            for (int d = 3; (int64_t)d * (int64_t)d <= (int64_t)max_x; d += 2) {
                const int d2 = d * d;
                const vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vx, d2, vl);

                const vbool32_t m_check = __riscv_vmand_mm_b32(
                    m_odd_cand,
                    __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_composite, vl), m_ge, vl),
                    vl);

                if (__riscv_vfirst_m_b32(m_check, vl) < 0) {
                    break;
                }

                const vint32m1_t v_rem = __riscv_vrem_vx_i32m1(vx, d, vl);
                const vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(v_rem, 0, vl);

                m_composite = __riscv_vmor_mm_b32(
                    m_composite, __riscv_vmand_mm_b32(m_div, m_check, vl), vl);
            }
        }

        const vbool32_t m_prime = __riscv_vmand_mm_b32(
            m_in,
            __riscv_vmor_mm_b32(
                m_eq2,
                __riscv_vmand_mm_b32(m_odd_cand, __riscv_vmnot_m_b32(m_composite, vl), vl),
                vl),
            vl);

        vacc = __riscv_vadd_vx_i32m1_m(m_prime, vacc, 1, vl);
    }

    const vint32m1_t vsum =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vl), vl);
    int32_t out = 0;
    __riscv_vse32_v_i32m1(&out, vsum, 1);
    return (int)out;
}
