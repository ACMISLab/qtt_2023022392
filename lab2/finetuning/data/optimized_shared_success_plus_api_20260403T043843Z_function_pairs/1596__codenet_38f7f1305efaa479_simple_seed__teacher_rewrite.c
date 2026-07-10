/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1596
 * Dataset record id: teacher::codenet_38f7f1305efaa479_simple_seed::grounded_direct_v1
 * sample_id: codenet_38f7f1305efaa479_simple_seed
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
int is_prime_with_divisors(int p, const int *divs, int n) {
    if (p < 2) return 0;
    int is_prime = 1;
    for (int i = 0; i < n; ++i) {
        int d = divs[i];
        if (d >= 2 && d <= p / d && p % d == 0) is_prime = 0;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_divisors(int p, const int *divs, int n)
{
    if (p < 2) {
        return 0;
    }
    if (n <= 0) {
        return 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divs + i), vl);
        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);

        vint64m2_t vd64 = __riscv_vsext_vf2_i64m2(vd, vl);
        vint64m2_t vsq = __riscv_vmul_vv_i64m2(vd64, vd64, vl);
        vbool32_t m_sq = __riscv_vmsle_vx_i64m2_b32(vsq, (int64_t)p, vl);

        vbool32_t m = __riscv_vmand_mm_b32(m_ge2, m_sq, vl);

        vint32m1_t vp = __riscv_vmv_v_x_i32m1(p, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vp, vd, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        m = __riscv_vmand_mm_b32(m, m_rem0, vl);
        if (__riscv_vcpop_m_b32(m, vl) != 0) {
            return 0;
        }

        i += (int)vl;
    }

    return 1;
}
