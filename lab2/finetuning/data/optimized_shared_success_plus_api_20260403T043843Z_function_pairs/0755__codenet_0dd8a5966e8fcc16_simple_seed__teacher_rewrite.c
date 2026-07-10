/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0755
 * Dataset record id: teacher::codenet_0dd8a5966e8fcc16_simple_seed::grounded_direct_v1
 * sample_id: codenet_0dd8a5966e8fcc16_simple_seed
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
int ToInt(const char *restrict str, int n) {
    int a = 0;
    for (int i = 0; i < n; ++i) {
        a = a * 10 + (str[i] - '0');
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ToInt(const char *restrict str, int n)
{
    if (n <= 0) return 0;

    while (n > 0 && str[0] == '0') {
        ++str;
        --n;
    }
    if (n <= 0) return 0;

    size_t remaining = (size_t)n;
    const uint8_t *p = (const uint8_t *)str + (size_t)n - 1;

    size_t vlmax = __riscv_vsetvl_e32m1(remaining);
    uint32_t pow10_lut[vlmax];
    uint32_t pow = 1;
    for (size_t i = 0; i < vlmax; ++i) {
        pow10_lut[i] = pow;
        pow *= 10u;
    }

    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0, vlmax);
    uint32_t pow10_base = 1;

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint8mf4_t vch = __riscv_vlse8_v_u8mf4(p, (ptrdiff_t)-1, vl);
        vuint8mf4_t vdig8 = __riscv_vsub_vx_u8mf4(vch, (uint8_t)'0', vl);
        vuint32m1_t vdig = __riscv_vzext_vf4_u32m1(vdig8, vl);

        vuint32m1_t vpow = __riscv_vle32_v_u32m1(pow10_lut, vl);
        if (pow10_base != 1) {
            vpow = __riscv_vmul_vx_u32m1(vpow, pow10_base, vl);
        }

        vuint64m2_t vprod = __riscv_vwmulu_vv_u64m2(vdig, vpow, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, vprod, vl);

        for (size_t t = 0; t < vl; ++t) {
            pow10_base *= 10u;
        }

        p -= vl;
        remaining -= vl;
    }

    vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, (size_t)1);
    vuint64m1_t vres = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero, vlmax);

    uint64_t sum = 0;
    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    __riscv_vse64_v_u64m1(&sum, vres, vl1);

    return (int)sum;
}
