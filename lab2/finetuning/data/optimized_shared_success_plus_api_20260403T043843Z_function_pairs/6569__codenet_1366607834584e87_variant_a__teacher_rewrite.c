/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6569
 * Dataset record id: teacher::codenet_1366607834584e87_variant_a::typed_lane_retry_v1
 * sample_id: codenet_1366607834584e87_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long propagate_stride_penalty(int *values, long long n, int floor_value)
{
    long long total = 0;
    if (values == 0 || n <= 0) {
        return 0;
    }

    for (long long i = 3; i < n; i += 2) {
        int gate = values[i];
        if (gate > 0) {
            if (i > (n - 1) / i) {
                continue;
            }
            long long start = i * i;
            int penalty = (gate % 5) + 1;

            for (long long j = start; j < n; j += i) {
                int *cell = values + j;
                int next = *cell - penalty;
                if (next < floor_value) {
                    *cell = floor_value;
                } else {
                    *cell = next;
                }
            }
        }
    }

    for (long long k = 0; k < n; ++k) {
        total += values[k];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long propagate_stride_penalty(int *values, long long n, int floor_value)
{
    long long total = 0;
    if (values == 0 || n <= 0) {
        return 0;
    }

    for (long long i = 3; i < n; i += 2) {
        int gate = values[i];
        if (gate > 0) {
            if (i > (n - 1) / i) {
                continue;
            }
            long long start = i * i;
            int penalty = (gate % 5) + 1;

            for (long long j = start; j < n; j += i) {
                int *cell = values + j;
                int next = *cell - penalty;
                if (next < floor_value) {
                    *cell = floor_value;
                } else {
                    *cell = next;
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (long long k = 0; k < n; ) {
        size_t vl = __riscv_vsetvl_e64m2((size_t)(n - k));
        vint32m1_t v = __riscv_vle32_v_i32m1(values + k, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        k += (long long)vl;
    }
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t partial = 0;
    __riscv_vse64_v_i64m1(&partial, red, 1);
    total += (long long)partial;

    return total;
}
