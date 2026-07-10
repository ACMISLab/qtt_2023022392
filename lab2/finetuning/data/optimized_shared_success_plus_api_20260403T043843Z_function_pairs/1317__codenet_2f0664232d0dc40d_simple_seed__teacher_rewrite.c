/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1317
 * Dataset record id: teacher::codenet_2f0664232d0dc40d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f0664232d0dc40d_simple_seed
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
void simple_seed_sieve_mark(_Bool *restrict vec, int max_size, int size) {
    for (int i = 3; i < max_size; i += 2) {
        if (vec[i]) {
            for (int j = 2; i * j < size; ++j) {
                vec[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve_mark(_Bool *restrict vec, int max_size, int size)
{
    uint8_t *vec_u8 = (uint8_t *)vec;

    for (int i = 3; i < max_size; i += 2) {
        if (vec_u8[i]) {
            const int64_t i64 = (int64_t)i;
            int64_t k = i64 * 2;
            ptrdiff_t stride = (ptrdiff_t)i;

            while (k < (int64_t)size) {
                int64_t remaining = (((int64_t)size - 1 - k) / i64) + 1;
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(vec_u8 + (ptrdiff_t)k, stride, vzero, vl);
                k += (int64_t)vl * i64;
            }
        }
    }
}
