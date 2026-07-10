/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3505
 * Dataset record id: teacher::codenet_85e9be447b87f3ca_simple_seed::grounded_direct_v1
 * sample_id: codenet_85e9be447b87f3ca_simple_seed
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
int isPrime(int num, const int *divisors, int divisor_count) {
    if (num <= 1) return 0;
    int composite = 0;
    for (int i = 0; i < divisor_count; ++i) {
        int d = divisors[i];
        int valid = d > 1;
        int in_range = (long long)d * (long long)d <= (long long)num;
        int hit = valid && in_range && (num % d == 0);
        composite += hit;
    }
    return composite == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(int num, const int *divisors, int divisor_count)
{
    if (num <= 1) return 0;

    if (divisor_count <= 0) return 1;

    int i = 0;
    while (i < divisor_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(divisor_count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divisors + i), vl);

        vbool32_t m_valid = __riscv_vmsgt_vx_i32m1_b32(vd, 1, vl);
        vint64m2_t d64 = __riscv_vwadd_vx_i64m2(vd, 0, vl);
        vint64m2_t sq = __riscv_vmul_vv_i64m2(d64, d64, vl);
        vbool32_t m_in_range = __riscv_vmsle_vx_i64m2_b32(sq, (long long)num, vl);
        vbool32_t m_use = __riscv_vmand_mm_b32(m_valid, m_in_range, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(num, vl);
        vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_use, vn, vd, vl);
        vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(r, 0, vl);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_use, m_div0, vl);
        if (__riscv_vcpop_m_b32(m_hit, vl) != 0) {
            return 0;
        }

        i += (int)vl;
    }

    return 1;
}
