/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6221
 * Dataset record id: teacher::codenet_b08e992cf1ceeece_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b08e992cf1ceeece_simple_seed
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
int is_prime_from_candidates(int n, const int *candidates, int count, int *marks) {
    int has_divisor = 0;
    for (int i = 0; i < count; ++i) {
        int d = candidates[i];
        int hit = (d >= 2) && ((long long)d * (long long)d <= (long long)n) && (n % d == 0);
        marks[i] = hit;
        has_divisor += hit;
    }
    return (n == 2) || ((n > 2) && (has_divisor == 0));
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_candidates(int n, const int *candidates, int count, int *marks)
{
    int limit = 1;
    long long nn = (long long)n;
    if (nn > 0) {
        long long r = (long long)__builtin_sqrt((double)nn);
        while ((r + 1) * (r + 1) <= nn) {
            ++r;
        }
        while (r * r > nn) {
            --r;
        }
        limit = (int)r;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const int32_t *cand32 = (const int32_t *)candidates;
    int32_t *marks32 = (int32_t *)marks;

    for (int i = 0; i < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1(cand32 + (size_t)i, vl);
        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);
        vbool32_t m_lelim = __riscv_vmsle_vx_i32m1_b32(vd, limit, vl);
        vbool32_t m_valid = __riscv_vmand_mm_b32(m_ge2, m_lelim, vl);

        vint32m1_t vN = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vD = __riscv_vmax_vx_i32m1(vd, 1, vl);
        vint32m1_t vR = __riscv_vrem_vv_i32m1(vN, vD, vl);
        vbool32_t m_r0 = __riscv_vmseq_vx_i32m1_b32(vR, 0, vl);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_valid, m_r0, vl);

        vint32m1_t hits = __riscv_vmv_v_x_i32m1(0, vl);
        hits = __riscv_vadd_vx_i32m1_m(m_hit, hits, 1, vl);

        __riscv_vse32_v_i32m1(marks32 + (size_t)i, hits, vl);
        acc = __riscv_vadd_vv_i32m1(acc, hits, vl);

        i += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vZero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vSum = __riscv_vredsum_vs_i32m1_i32m1(acc, vZero, vlmax);
    int has_divisor = __riscv_vmv_x_s_i32m1_i32(vSum);

    return (n == 2) || ((n > 2) && (has_divisor == 0));
}
