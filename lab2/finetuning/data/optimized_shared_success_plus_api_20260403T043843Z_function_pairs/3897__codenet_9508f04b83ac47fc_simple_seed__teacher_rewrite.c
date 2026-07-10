/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3897
 * Dataset record id: teacher::codenet_9508f04b83ac47fc_simple_seed::grounded_direct_v1
 * sample_id: codenet_9508f04b83ac47fc_simple_seed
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
int is_prime_with_divisors(int n, const int *divisors, int count) {
    int is_prime = 1;
    if (n < 2) is_prime = 0;
    if (n != 2 && (n % 2 == 0)) is_prime = 0;
    for (int i = 0; i < count; ++i) {
        int d = divisors[i];
        int active = (d >= 3) && ((d % 2) != 0) && (d * d <= n);
        int hit = (d != 0) && (n % d == 0);
        if (active && hit) is_prime = 0;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_divisors(int n, const int *divisors, int count)
{
    if (n < 2) return 0;
    if ((n & 1) == 0 && n != 2) return 0;

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(count - i));
        vint32m8_t vd = __riscv_vle32_v_i32m8((const int32_t *)(divisors + i), vl);

        vbool4_t m_nz = __riscv_vmsne_vx_i32m8_b4(vd, 0, vl);
        vbool4_t m_ge3 = __riscv_vmsge_vx_i32m8_b4(vd, 3, vl);

        vint32m8_t vodd = __riscv_vand_vx_i32m8(vd, 1, vl);
        vbool4_t m_odd = __riscv_vmsne_vx_i32m8_b4(vodd, 0, vl);

        vint32m8_t vd2 = __riscv_vmul_vv_i32m8(vd, vd, vl);
        vbool4_t m_d2_le = __riscv_vmsle_vx_i32m8_b4(vd2, n, vl);

        vbool4_t m_active = __riscv_vmand_mm_b4(m_ge3, m_odd, vl);
        m_active = __riscv_vmand_mm_b4(m_active, m_d2_le, vl);

        vbool4_t m_do = __riscv_vmand_mm_b4(m_active, m_nz, vl);
        if (__riscv_vcpop_m_b4(m_do, vl) != 0) {
            vint32m8_t vn = __riscv_vmv_v_x_i32m8(n, vl);
            vint32m8_t vrem = __riscv_vrem_vv_i32m8_m(m_do, vn, vd, vl);
            vbool4_t m_rem0 = __riscv_vmseq_vx_i32m8_b4(vrem, 0, vl);
            vbool4_t m_hit = __riscv_vmand_mm_b4(m_do, m_rem0, vl);
            if (__riscv_vcpop_m_b4(m_hit, vl) != 0) return 0;
        }

        i += (int)vl;
    }

    return 1;
}
