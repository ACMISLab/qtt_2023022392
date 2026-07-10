/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1164
 * Dataset record id: teacher::codenet_298238f6cf243a42_simple_seed::grounded_direct_v1
 * sample_id: codenet_298238f6cf243a42_simple_seed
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
int is_prime(int n, const int *candidates, int m) {
    if (n <= 1) return 0;
    int is_prime_flag = 1;
    for (int i = 0; i < m; ++i) {
        int d = *(candidates + i);
        int active = d * d <= n;
        int divisible = (d > 1) && (n % d == 0);
        is_prime_flag = is_prime_flag && (!active || !divisible);
    }
    return is_prime_flag;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(int n, const int *candidates, int m)
{
    if (n <= 1) return 0;

    int i = 0;
    while (i < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(candidates + i), vl);

        vbool32_t m_gt1 = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vl);
        vint64m2_t vsq = __riscv_vwmul_vv_i64m2(vd, vd, vl);
        vbool32_t m_active = __riscv_vmsle_vx_i64m2_b32(vsq, (int64_t)n, vl);
        vbool32_t m_do = __riscv_vmand_mm_b32(m_gt1, m_active, vl);

        if (__riscv_vcpop_m_b32(m_do, vl)) {
            vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
            vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_do, vn, vd, vl);
            vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_zero, m_do, vl);
            if (__riscv_vcpop_m_b32(m_hit, vl)) {
                return 0;
            }
        }

        i += (int)vl;
    }

    return 1;
}
