/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1936
 * Dataset record id: teacher::codenet_45617677e03f39b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_45617677e03f39b7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
double digit_sum_ratio_from_buf(const double *buf, int idx) {
    double x = buf[idx];
    long long n = (long long)(x < 0.0 ? -x : x);
    long long s = 0;
    long long currN = n;
    while (currN >= 1) {
        s += currN % 10;
        currN /= 10;
    }
    if (s == 0) s = 1;
    return x / (double)s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double digit_sum_ratio_from_buf(const double *buf, int idx)
{
    double x = buf[idx];
    double ax = (x < 0.0) ? -x : x;
    long long n = (long long)ax;

    int32_t digits[32];
    int digit_count = 0;
    long long currN = n;
    while (currN >= 1) {
        digits[digit_count++] = (int32_t)(currN % 10);
        currN /= 10;
    }

    long long s = 0;
    if (digit_count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)digit_count);
        const int step = (int)vl;
        const int vec_len = (digit_count / step) * step;

        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
        for (int i = 0; i < vec_len; i += step) {
            const vint32m1_t vdig = __riscv_vle32_v_i32m1(digits + i, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vdig, vl);
        }

        const size_t vl1 = __riscv_vsetvl_e32m1(1);
        const vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, vl1);
        const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero1, vl);
        int32_t tmp = 0;
        __riscv_vse32_v_i32m1(&tmp, red, vl1);
        s = (long long)tmp;

        for (int i = vec_len; i < digit_count; ++i) {
            s += (long long)digits[i];
        }
    }

    if (s == 0) s = 1;
    return x / (double)s;
}
