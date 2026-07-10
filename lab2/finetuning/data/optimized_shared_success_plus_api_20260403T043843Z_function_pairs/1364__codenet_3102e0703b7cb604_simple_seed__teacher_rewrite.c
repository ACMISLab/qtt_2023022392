/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1364
 * Dataset record id: teacher::codenet_3102e0703b7cb604_simple_seed::grounded_direct_v1
 * sample_id: codenet_3102e0703b7cb604_simple_seed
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
int digits_to_int(const int *restrict a, int n) {
    int res = 0;
    for (int i = 0; i < n; ++i) {
        res = res * 10 + a[i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int digits_to_int(const int *restrict a, int n)
{
    if (n <= 0) {
        return 0;
    }

    int res = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)9);

    int32_t pow10[10];
    int32_t pow_desc[9];
    pow10[0] = 1;
    for (size_t i = 1; i <= vlmax; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }
    for (size_t i = 0; i < vlmax; ++i) {
        pow_desc[i] = pow10[vlmax - 1 - i];
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int idx = 0; idx < n; ) {
        size_t remaining = (size_t)(n - idx);
        size_t vl = remaining < vlmax ? remaining : vlmax;
        vl = __riscv_vsetvl_e32m1(vl);

        vint32m1_t vdig = __riscv_vle32_v_i32m1((const int32_t *)(a + idx), vl);
        const int32_t *pp = pow_desc + (vlmax - vl);
        vint32m1_t vp = __riscv_vle32_v_i32m1(pp, vl);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vdig, vp, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vprod, vzero, vl);
        int block = __riscv_vmv_x_s_i32m1_i32(vsum);

        res = res * pow10[vl] + block;
        idx += (int)vl;
    }

    return res;
}
