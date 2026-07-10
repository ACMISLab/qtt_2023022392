/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5346
 * Dataset record id: teacher::codenet_d46ff34c38f32185_simple_seed::grounded_direct_v1
 * sample_id: codenet_d46ff34c38f32185_simple_seed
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
void Eratosthenes(int N, int *restrict arr) {
    for (int i = 0; i < N; ++i) {
        arr[i] = 1;
    }
    for (int i = 2; i * i < N; ++i) {
        int active = (arr[i] != 0);
        for (int j = i * i; j < N; j += i) {
            arr[j] = active ? 0 : arr[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(int N, int *restrict arr)
{
    int i = 0;
    for (; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(N - i));
        vint32m8_t ones = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(arr + i), ones, vl);
        i += (int)vl;
    }

    for (int p = 2; p * p < N; ++p) {
        if (arr[p] != 0) {
            for (int j = p * p; j < N; j += p) {
                arr[j] = 0;
            }
        }
    }
}
