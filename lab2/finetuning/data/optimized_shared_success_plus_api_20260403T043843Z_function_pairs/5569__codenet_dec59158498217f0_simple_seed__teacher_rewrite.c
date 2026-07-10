/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5569
 * Dataset record id: teacher::codenet_dec59158498217f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_dec59158498217f0_simple_seed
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
void simple_seed(int N, int *restrict arr) {
    for (int i = 0; i < N; ++i) {
        arr[i] = 1;
    }
    for (int i = 2; 1LL * i * i < N; ++i) {
        if (arr[i]) {
            for (int k = i * 2; k < N; k += i) {
                arr[k] = 0;
            }
        }
    }
    if (N > 0) {
        arr[0] = 0;
    }
    if (N > 1) {
        arr[1] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int N, int *restrict arr)
{
    int i = 0;
    for (; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(arr + i), v1, vl);
        i += (int)vl;
    }

    for (int p = 2; 1LL * p * p < N; ++p) {
        if (arr[p]) {
            const long stride_bytes = (long)p * (long)sizeof(int32_t);

            for (int k = p * p; k < N; ) {
                int remaining = N - k;
                size_t count = (size_t)((remaining + p - 1) / p);
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(arr + k), stride_bytes, vz, vl);
                k += (int)((size_t)p * vl);
            }
        }
    }

    if (N > 0) arr[0] = 0;
    if (N > 1) arr[1] = 0;
}
