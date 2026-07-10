/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2816
 * Dataset record id: teacher::codenet_6797c4cf347107a4_variant_a::grounded_direct_v1
 * sample_id: codenet_6797c4cf347107a4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
long long batch_mod_pow_reduce(const int *base, const int *exp, int n, int mod) {
    long long total = 0;
    int i = 0;
    if (mod <= 1) return 0;
    while (i < n) {
        long long x = (long long)base[i] % mod;
        int y = exp[i];
        long long res = 1 % mod;
        while (y > 0) {
            if (y & 1) {
                res = (res * x) % mod;
            }
            y = y >> 1;
            x = (x * x) % mod;
        }
        total += res;
        total %= mod;
        i++;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long batch_mod_pow_reduce(const int *base, const int *exp, int n, int mod)
{
    if (mod <= 1) return 0;
    if (n <= 0) return 0;

    const int64_t mod_l = (int64_t)mod;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vbase32 = __riscv_vle32_v_i32m1((const int32_t *)(base + i), vl);
        vint32m1_t vy = __riscv_vle32_v_i32m1((const int32_t *)(exp + i), vl);

        vint64m2_t vx = __riscv_vwcvt_x_x_v_i64m2(vbase32, vl);
        vx = __riscv_vrem_vx_i64m2(vx, mod_l, vl);
        vint64m2_t vres = __riscv_vmv_v_x_i64m2(1, vl);

        for (int iter = 0; iter < 31; ++iter) {
            vbool32_t m_active = __riscv_vmsgt_vx_i32m1_b32(vy, 0, vl);
            vint32m1_t vy_and1 = __riscv_vand_vx_i32m1(vy, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vy_and1, 0, vl);
            vbool32_t m_mul = __riscv_vmand_mm_b32(m_active, m_odd, vl);

            vint64m2_t prod = __riscv_vmul_vv_i64m2(vres, vx, vl);
            prod = __riscv_vrem_vx_i64m2(prod, mod_l, vl);
            vres = __riscv_vmerge_vvm_i64m2(vres, prod, m_mul, vl);

            vy = __riscv_vsra_vx_i32m1(vy, 1, vl);
            vint64m2_t xsq = __riscv_vmul_vv_i64m2(vx, vx, vl);
            vx = __riscv_vrem_vx_i64m2(xsq, mod_l, vl);
        }

        vacc = __riscv_vadd_vv_i64m2(vacc, vres, vl);
        vacc = __riscv_vrem_vx_i64m2(vacc, mod_l, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    total %= (long long)mod;
    return total;
}
