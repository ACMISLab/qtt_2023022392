/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5825
 * Dataset record id: teacher::codenet_f3e36a27062c384c_simple_seed::grounded_direct_v1
 * sample_id: codenet_f3e36a27062c384c_simple_seed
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
void mark_composites(int *isPrime, int MAX) {
    isPrime[0] = 0;
    isPrime[1] = 0;
    for (int i = 2; i * i <= MAX; ++i) {
        if (isPrime[i]) {
            for (int j = i * 2; j < MAX; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *isPrime, int MAX) {
    size_t vl2 = __riscv_vsetvl_e32m1((size_t)2);
    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vl2);
    __riscv_vse32_v_i32m1((int32_t *)isPrime, vzero2, vl2);

    for (int i = 2; i * i <= MAX; ++i) {
        if (isPrime[i]) {
            int j = i * 2;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            while (j < MAX) {
                int remaining = ((MAX - 1 - j) / i) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isPrime + j), byte_stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
