/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5609
 * Dataset record id: teacher::codenet_e2171f9f4cdf31d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2171f9f4cdf31d9_simple_seed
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
void simple_seed(int M, int *restrict isPrime) {
    for (int i = 2; i <= M; ++i) {
        isPrime[i] = 1;
    }
    for (int i = 2; i * i <= M; ++i) {
        if (isPrime[i]) {
            for (int j = i + i; j <= M; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int M, int *restrict isPrime)
{
    if (M < 2) return;

    int32_t *p = (int32_t *)isPrime;

    for (int i = 2; i <= M; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(M - i + 1));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, vone, vl);
        i += (int)vl;
    }

    for (int i = 2; (int64_t)i * (int64_t)i <= (int64_t)M; ++i) {
        if (p[i]) {
            const long stride = (long)i * (long)sizeof(int32_t);
            for (int j = i + i; j <= M; ) {
                int remaining = (M - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + j, stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
