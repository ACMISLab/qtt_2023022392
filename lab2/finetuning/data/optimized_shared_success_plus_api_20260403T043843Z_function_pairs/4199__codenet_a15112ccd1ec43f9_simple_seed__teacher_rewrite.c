/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4199
 * Dataset record id: teacher::codenet_a15112ccd1ec43f9_simple_seed::grounded_direct_v1
 * sample_id: codenet_a15112ccd1ec43f9_simple_seed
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
int is_prime_simple(int n, const int *primes, int primescnt) {
    int flg = 0;
    int j;
    if (n < 2) return 0;
    for (j = 0; j < primescnt && primes[j] > 1 && primes[j] <= n / primes[j]; ++j) {
        if (n % primes[j] == 0) {
            flg = 1;
        }
    }
    return flg == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_simple(int n, const int *primes, int primescnt)
{
    if (n < 2) return 0;

    const int32_t *primes32 = (const int32_t *)primes;
    int j = 0;

    while (j < primescnt) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(primescnt - j));
        const vint32m1_t vp = __riscv_vle32_v_i32m1(primes32 + j, vl);

        const vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vp, 1, vl);

        const vint32m1_t vp_safe = __riscv_vmax_vx_i32m1(vp, 2, vl);
        const vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        const vint32m1_t vq = __riscv_vdiv_vv_i32m1(vn, vp_safe, vl);
        const vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vp, vq, vl);

        const vbool32_t m_valid = __riscv_vmand_mm_b32(m_gt1, m_le, vl);
        const vbool32_t m_invalid = __riscv_vmnot_m_b32(m_valid, vl);
        const long first_invalid = __riscv_vfirst_m_b32(m_invalid, vl);

        const size_t vl_check = (first_invalid >= 0) ? (size_t)first_invalid : vl;
        if (vl_check != 0) {
            const vint32m1_t vn_chk = __riscv_vmv_v_x_i32m1(n, vl_check);
            const vint32m1_t rem = __riscv_vrem_vv_i32m1(vn_chk, vp, vl_check);
            const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl_check);
            if (__riscv_vfirst_m_b32(m_div0, vl_check) >= 0) return 0;
        }

        if (first_invalid >= 0) break;

        j += (int)vl;
    }

    return 1;
}
