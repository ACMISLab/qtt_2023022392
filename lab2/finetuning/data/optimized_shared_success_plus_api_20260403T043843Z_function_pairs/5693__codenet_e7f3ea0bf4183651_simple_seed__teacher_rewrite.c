/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5693
 * Dataset record id: teacher::codenet_e7f3ea0bf4183651_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7f3ea0bf4183651_simple_seed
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
int is_prime_with_divisors(long long x, const long long *divs, int div_count) {
    if (x < 2) return 0;
    if (x == 2) return 1;
    if (x % 2 == 0) return 0;
    int idx = 0;
    int prime = 1;
    while (idx < div_count) {
        long long d = *(divs + idx);
        int in_range = (d >= 3) && (d <= x / d);
        int hit = in_range && (x % d == 0);
        prime = prime && !hit;
        idx += 1;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_divisors(long long x, const long long *divs, int div_count)
{
    if (x < 2) return 0;
    if (x == 2) return 1;
    if ((x % 2) == 0) return 0;

    if (div_count <= 0) {
        return 1;
    }

    const int64_t sx = (int64_t)x;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)div_count);
    vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vint64m1_t xvec = __riscv_vmv_v_x_i64m1(sx, vlmax);

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vbool64_t hit_acc = __riscv_vmsne_vx_i64m1_b64(vzero, 0, vlmax);

    int idx = 0;
    while (idx < div_count) {
        size_t remaining = (size_t)(div_count - idx);
        vbool64_t m_active = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)remaining, vlmax);

        vint64m1_t dvec = __riscv_vle64_v_i64m1_m(m_active, (const int64_t *)(divs + idx), vlmax);
        dvec = __riscv_vmerge_vvm_i64m1(dvec, vzero, m_active, vlmax);

        vbool64_t m_ge3 = __riscv_vmsge_vx_i64m1_b64(dvec, (int64_t)3, vlmax);
        vint64m1_t d_safe = __riscv_vmax_vx_i64m1(dvec, (int64_t)3, vlmax);

        vint64m1_t q = __riscv_vdiv_vv_i64m1(xvec, d_safe, vlmax);
        vbool64_t m_le_q = __riscv_vmsle_vv_i64m1_b64(dvec, q, vlmax);

        vbool64_t m_in_range = __riscv_vmand_mm_b64(m_active, m_ge3, vlmax);
        m_in_range = __riscv_vmand_mm_b64(m_in_range, m_le_q, vlmax);

        vint64m1_t r = __riscv_vrem_vv_i64m1(xvec, d_safe, vlmax);
        vbool64_t m_zero = __riscv_vmseq_vx_i64m1_b64(r, (int64_t)0, vlmax);
        vbool64_t m_hit = __riscv_vmand_mm_b64(m_in_range, m_zero, vlmax);
        hit_acc = __riscv_vmor_mm_b64(hit_acc, m_hit, vlmax);

        idx += (int)vlmax;
    }

    return (__riscv_vcpop_m_b64(hit_acc, vlmax) == 0) ? 1 : 0;
}
