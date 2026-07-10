/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5362
 * Dataset record id: teacher::codenet_d56ffb7d9f31df8b_simple_seed::grounded_direct_v1
 * sample_id: codenet_d56ffb7d9f31df8b_simple_seed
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
int simple_seed(const int *restrict S, int L) {
    int min = S[0];
    for (int i = 1; i < L; ++i) {
        min = min * 10 + S[i];
    }
    int max = S[L - 1];
    for (int i = L - 2; i >= 0; --i) {
        max = max * 10 + S[i];
    }
    return max - min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *restrict S, int L)
{
    int pow10[L];
    pow10[0] = 1;
    for (int i = 1; i < L; ++i) {
        pow10[i] = pow10[i - 1] * 10;
    }

    size_t vlacc = __riscv_vsetvl_e64m2((size_t)L);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlacc);

    ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);
    for (int i = 0; i < L; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(L - i));

        vint32m1_t vS = __riscv_vle32_v_i32m1((const int32_t *)(S + i), vl);
        vint32m1_t vWf = __riscv_vle32_v_i32m1((const int32_t *)(pow10 + i), vl);
        vint32m1_t vWr = __riscv_vlse32_v_i32m1((const int32_t *)(pow10 + (L - 1 - i)), neg_stride, vl);
        vint32m1_t vDiff = __riscv_vsub_vv_i32m1(vWf, vWr, vl);

        vint64m2_t vProd = __riscv_vwmul_vv_i64m2(vS, vDiff, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vProd, vl);

        i += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlacc);
    long long sum = 0;
    __riscv_vse64_v_i64m1(&sum, vred, 1);

    return (int)sum;
}
