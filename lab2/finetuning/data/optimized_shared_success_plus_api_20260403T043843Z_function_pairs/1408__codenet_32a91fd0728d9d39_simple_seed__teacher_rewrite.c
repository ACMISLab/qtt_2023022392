/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1408
 * Dataset record id: teacher::codenet_32a91fd0728d9d39_simple_seed::grounded_direct_v1
 * sample_id: codenet_32a91fd0728d9d39_simple_seed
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
int count_primes_stride2(const int *arr, int m, int l) {
    int cnt = 0;
    for (int idx = m; idx <= 2 * l; idx += 2) {
        int a = arr[idx];
        int is_prime = (a >= 2);
        for (int j = 2; j * j <= a; ++j) {
            if (a % j == 0) {
                is_prime = 0;
            }
        }
        cnt += is_prime;
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_stride2(const int *arr, int m, int l)
{
    int end = 2 * l;
    if (m > end) {
        return 0;
    }

    int max_a = 0;
    for (int idx = m; idx <= end; idx += 2) {
        int a = arr[idx];
        if (a > max_a) {
            max_a = a;
        }
    }
    if (max_a < 2) {
        return 0;
    }

    int limit = (int)sqrt((double)max_a);

    const ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int32_t));
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);

    int count = ((end - m) / 2) + 1;
    for (int step = 0; step < count; step += (int)vlmax) {
        int remaining = count - step;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *base = (const int32_t *)(arr + (ptrdiff_t)m + (ptrdiff_t)2 * (ptrdiff_t)step);
        vint32m1_t va = __riscv_vlse32_v_i32m1_m(m_valid, base, byte_stride, vlmax);
        va = __riscv_vmerge_vvm_i32m1(vzero, va, m_valid, vlmax);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(va, 2, vlmax);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(va, 2, vlmax);
        vint32m1_t vand1 = __riscv_vand_vx_i32m1(va, 1, vlmax);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vlmax);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vlmax);
        vbool32_t m_candidate = __riscv_vmand_mm_b32(m_ge2, m_odd, vlmax);
        vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_candidate, vlmax);

        for (int j = 3; j <= limit; j += 2) {
            int j2 = j * j;
            vbool32_t m_a_ge = __riscv_vmsge_vx_i32m1_b32(va, j2, vlmax);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_candidate, m_prime, vlmax);
            m_need = __riscv_vmand_mm_b32(m_need, m_a_ge, vlmax);

            vint32m1_t vr = __riscv_vrem_vx_i32m1(va, j, vlmax);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vlmax);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_need, m_div0, vlmax);
            m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_comp, vlmax), vlmax);
        }

        vint32m1_t vprime = __riscv_vmerge_vvm_i32m1(vzero, vone, m_prime, vlmax);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vprime, vlmax);
    }

    vint32m1_t vcnt_red = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vcnt_red);
}
