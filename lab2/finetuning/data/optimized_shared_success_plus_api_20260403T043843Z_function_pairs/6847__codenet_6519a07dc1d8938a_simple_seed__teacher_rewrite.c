/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6847
 * Dataset record id: teacher::codenet_6519a07dc1d8938a_simple_seed::grounded_direct_v1
 * sample_id: codenet_6519a07dc1d8938a_simple_seed
 * split: val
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
void Eratosthenes(int N, int *restrict is_prime) {
    for (int i = 0; i < N; ++i) {
        is_prime[i] = 1;
    }
    if (N > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < N; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j < N; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void Eratosthenes(int N, int *restrict is_prime)
{
    if (N <= 0) {
        return;
    }

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), vone, vl);
        i += (int)vl;
    }

    if (N > 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i * i < N; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j < N) {
                int remaining = N - j;
                size_t max_elems = (size_t)((remaining + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(max_elems);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), stride_bytes, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
