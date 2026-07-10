/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7231
 * Dataset record id: teacher::codenet_0337b1e1239cb176_simple_seed::grounded_direct_v1
 * sample_id: codenet_0337b1e1239cb176_simple_seed
 * split: test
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
long long stol_simple(const char *restrict s, int L) {
    long long r = 1;
    long long res = 0;
    for (int i = L - 1; i >= 0; --i, r *= 10) {
        res += (long long)(s[i] - '0') * r;
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stol_simple(const char *restrict s, int L)
{
    if (L <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);

    int64_t pow10[64 + 1];
    if (vlmax > 64) vlmax = 64;

    pow10[0] = 1;
    for (size_t k = 1; k <= vlmax; ++k) pow10[k] = pow10[k - 1] * 10;

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    long long r = 1;
    int i = L;
    while (i > 0) {
        size_t vl = __riscv_vsetvl_e8mf8((size_t)i);

        const int8_t *p = (const int8_t *)(s + i - 1);
        vint8mf8_t vch8 = __riscv_vlse8_v_i8mf8(p, (ptrdiff_t)-1, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t vdig = __riscv_vsext_vf8_i64m1(vch8, vl);
        vdig = __riscv_vadd_vx_i64m1(vdig, -(int64_t)'0', vl);

        vint64m1_t vpows = __riscv_vle64_v_i64m1(pow10, vl);
        vint64m1_t vweights = __riscv_vmul_vx_i64m1(vpows, (int64_t)r, vl);
        vint64m1_t vprod = __riscv_vmul_vv_i64m1(vdig, vweights, vl);

        vacc = __riscv_vadd_vv_i64m1(vacc, vprod, vl);

        r *= (long long)pow10[vl];
        i -= (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);

    int64_t sum;
    __riscv_vse64_v_i64m1(&sum, vsum, 1);
    return (long long)sum;
}
