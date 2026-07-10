/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1624
 * Dataset record id: teacher::codenet_39e2467cc5e05c53_simple_seed::grounded_direct_v1
 * sample_id: codenet_39e2467cc5e05c53_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
unsigned long long s2ull(const char *restrict s, int n) {
    unsigned long long res = 0;
    for (int i = 0; i < n; ++i) {
        res = res * 10ull + (unsigned long long)(s[i] - '0');
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long s2ull(const char *restrict s, int n)
{
    if (n <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m4((size_t)-1);
    uint64_t pow10_step[vlmax + 1];
    pow10_step[0] = 1;
    for (size_t i = 1; i <= vlmax; ++i) {
        pow10_step[i] = pow10_step[i - 1] * 10ull;
    }

    size_t tail = (size_t)n % vlmax;
    const uint8_t *p = (const uint8_t *)s + (size_t)n - 1;

    uint64_t scalar_sum = 0;
    uint64_t pow_base = 1;
    for (size_t t = 0; t < tail; ++t) {
        uint64_t digit = (uint64_t)((int)p[0] - (int)'0');
        scalar_sum += digit * pow_base;
        pow_base *= 10ull;
        --p;
    }

    size_t remaining = (size_t)n - tail;
    uint64_t pow_block_base = pow_base;

    vuint64m4_t vacc = __riscv_vmv_v_x_u64m4(0, vlmax);
    vuint64m4_t vpow10 = __riscv_vle64_v_u64m4(pow10_step, vlmax);

    while (remaining) {
        vuint8mf2_t vch = __riscv_vlse8_v_u8mf2(p, (ptrdiff_t)-1, vlmax);
        vuint8mf2_t vdig8 = __riscv_vsub_vx_u8mf2(vch, (uint8_t)'0', vlmax);
        vuint64m4_t vdig64 = __riscv_vzext_vf8_u64m4(vdig8, vlmax);

        vuint64m4_t vweights = __riscv_vmul_vx_u64m4(vpow10, pow_block_base, vlmax);
        vuint64m4_t vprod = __riscv_vmul_vv_u64m4(vdig64, vweights, vlmax);
        vacc = __riscv_vadd_vv_u64m4(vacc, vprod, vlmax);

        pow_block_base *= pow10_step[vlmax];
        remaining -= vlmax;
        p -= vlmax;
    }

    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(0, 1);
    vuint64m1_t vred = __riscv_vredsum_vs_u64m4_u64m1(vacc, vinit, vlmax);
    uint64_t vec_sum = __riscv_vmv_x_s_u64m1_u64(vred);

    return (unsigned long long)(vec_sum + scalar_sum);
}
