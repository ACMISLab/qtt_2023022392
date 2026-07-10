/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1391
 * Dataset record id: teacher::codenet_31b3b0e13fe71c3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_31b3b0e13fe71c3c_simple_seed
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
long long build_max_num_from_counts(int digit, int *restrict checkTable1) {
    long long max_num = 0;
    long long S = 1;

    for (int i = 1; i < digit; ++i) {
        S *= 10;
    }

    for (int k = 9; k >= 1; --k) {
        while (checkTable1[k] > 0) {
            max_num += S * k;
            checkTable1[k]--;
            S /= 10;
        }
    }

    S = 1;
    return max_num;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_max_num_from_counts(int digit, int *restrict checkTable1)
{
    int effective_digit = digit;
    if (effective_digit < 1) {
        effective_digit = 1;
    }

    int64_t pow10[effective_digit];
    pow10[effective_digit - 1] = 1;
    for (int i = effective_digit - 2; i >= 0; --i) {
        pow10[i] = pow10[i + 1] * 10;
    }

    int64_t digits[effective_digit];
    for (int i = 0; i < effective_digit; ++i) {
        digits[i] = 0;
    }

    int pos = 0;
    for (int k = 9; k >= 1; --k) {
        int cnt = checkTable1[k];
        if (cnt <= 0) {
            continue;
        }
        checkTable1[k] = 0;

        while (cnt-- > 0 && pos < effective_digit) {
            digits[pos++] = (int64_t)k;
        }
    }

    size_t len = (size_t)effective_digit;
    size_t vlmax = __riscv_vsetvl_e64m1(len);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e64m1(len - i);
        vint64m1_t vp = __riscv_vle64_v_i64m1(pow10 + i, vl);
        vint64m1_t vd = __riscv_vle64_v_i64m1(digits + i, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, __riscv_vmul_vv_i64m1(vp, vd, vl), vl);
        i += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);

    int64_t out[1];
    __riscv_vse64_v_i64m1(out, vsum, 1);
    return (long long)out[0];
}
