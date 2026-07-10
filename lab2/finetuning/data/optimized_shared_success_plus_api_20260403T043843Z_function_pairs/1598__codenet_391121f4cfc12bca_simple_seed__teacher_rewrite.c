/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1598
 * Dataset record id: teacher::codenet_391121f4cfc12bca_simple_seed::grounded_direct_v1
 * sample_id: codenet_391121f4cfc12bca_simple_seed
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
int saidai(const int *restrict a, int L) {
    int res = 0;
    for (int i = L; i >= 0; --i) {
        res = res * 10 + a[i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int saidai(const int *restrict a, int L)
{
    if (L < 0) {
        return 0;
    }

    size_t len = (size_t)L + 1u;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int64_t pow10[vlmax + 1];
    pow10[0] = 1;
    for (size_t j = 1; j <= vlmax; ++j) {
        pow10[j] = pow10[j - 1] * 10;
    }

    int64_t pow_base = 1;
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);

        vint32m1_t va32 = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint64m2_t va64 = __riscv_vsext_vf2_i64m2(va32, vl);

        vint64m2_t vpow = __riscv_vle64_v_i64m2(pow10, vl);
        vpow = __riscv_vmul_vx_i64m2(vpow, pow_base, vl);

        vint64m2_t vprod = __riscv_vmul_vv_i64m2(va64, vpow, vl);
        vsum = __riscv_vadd_vv_i64m2_tu(vsum, vsum, vprod, vl);

        pow_base *= pow10[vl];
        i += vl;
    }

    vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, z, vlmax);
    int64_t res = 0;
    __riscv_vse64_v_i64m1(&res, red, 1);
    return (int)res;
}
