/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3052
 * Dataset record id: teacher::codenet_71fe6628ad0104b0_variant_a::grounded_direct_v1
 * sample_id: codenet_71fe6628ad0104b0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long pascal_stride_conditional_reduce(const int *input, int length, int order, int stride, int gate) {
    if (input == 0 || length <= 0 || order < 0 || stride <= 0 || order > 120) {
        return 0;
    }

    long long max_offset = (long long)order * (long long)stride;
    if (max_offset >= (long long)length) {
        return 0;
    }

    long long coeff[121];
    for (int i = 0; i <= order; ++i) {
        coeff[i] = 0;
    }
    coeff[0] = 1;

    for (int row = 1; row <= order; ++row) {
        coeff[row] = 1;
        for (int col = row - 1; col > 0; --col) {
            coeff[col] = coeff[col] + coeff[col - 1];
        }
    }

    long long acc = 0;
    for (int i = 0; i <= order; ++i) {
        long long offset = (long long)i * (long long)stride;
        int x = input[offset];
        long long weighted = coeff[i] * (long long)x;

        if (x >= gate) {
            acc += weighted;
        } else {
            acc -= weighted;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long pascal_stride_conditional_reduce(const int *input, int length, int order,
                                          int stride, int gate)
{
    if (input == 0 || length <= 0 || order < 0 || stride <= 0 || order > 120) {
        return 0;
    }

    long long max_offset = (long long)order * (long long)stride;
    if (max_offset >= (long long)length) {
        return 0;
    }

    long long coeff[121];
    for (int i = 0; i <= order; ++i) {
        coeff[i] = 0;
    }
    coeff[0] = 1;

    for (int row = 1; row <= order; ++row) {
        coeff[row] = 1;
        for (int col = row - 1; col > 0; --col) {
            coeff[col] = coeff[col] + coeff[col - 1];
        }
    }

    int64_t weighted_signed[121];
    for (int i = 0; i <= order; ++i) {
        long long offset = (long long)i * (long long)stride;
        int x = input[offset];
        int64_t weighted = (int64_t)coeff[i] * (int64_t)x;
        weighted_signed[i] = (x >= gate) ? weighted : -weighted;
    }

    const int n = order + 1;
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);

    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vint64m1_t v = __riscv_vle64_v_i64m1(&weighted_signed[i], vl);
        vacc = __riscv_vadd_vv_i64m1_tu(vacc, vacc, v, vl);
        i += (int)vl;
    }

    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vred, 1);
    return (long long)total;
}
