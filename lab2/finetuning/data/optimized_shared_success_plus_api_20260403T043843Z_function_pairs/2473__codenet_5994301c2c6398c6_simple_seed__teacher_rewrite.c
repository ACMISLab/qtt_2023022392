/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2473
 * Dataset record id: teacher::codenet_5994301c2c6398c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_5994301c2c6398c6_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void Eratosthenes(float *restrict arr, int n) {
    for (int i = 0; i <= n; ++i) {
        arr[i] = 1.0f;
    }
    if (n >= 0) arr[0] = 0.0f;
    if (n >= 1) arr[1] = 0.0f;

    for (int i = 2; (long long)i * (long long)i <= (long long)n; ++i) {
        if (arr[i] != 0.0f) {
            for (int j = i * i; j <= n; j += i) {
                arr[j] = 0.0f;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(float *restrict arr, int n)
{
    if (n < 0) {
        return;
    }

    size_t total = (size_t)n + 1u;
    for (size_t idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e32m1(total - idx);
        vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        __riscv_vse32_v_f32m1(arr + idx, vone, vl);
        idx += vl;
    }

    arr[0] = 0.0f;
    if (n >= 1) {
        arr[1] = 0.0f;
    }

    for (int i = 2; (long long)i * (long long)i <= (long long)n; ++i) {
        if (arr[i] != 0.0f) {
            size_t j = (size_t)i * (size_t)i;
            size_t remaining = ((size_t)n - j) / (size_t)i + 1u;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(float);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                __riscv_vsse32_v_f32m1(arr + j, stride_bytes, vzero, vl);
                j += vl * (size_t)i;
                remaining -= vl;
            }
        }
    }
}
