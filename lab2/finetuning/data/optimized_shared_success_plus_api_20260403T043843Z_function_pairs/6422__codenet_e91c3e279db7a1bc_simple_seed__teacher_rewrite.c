/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6422
 * Dataset record id: teacher::codenet_e91c3e279db7a1bc_simple_seed::skeleton_first_v1
 * sample_id: codenet_e91c3e279db7a1bc_simple_seed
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
void mark_composites(int n, int *restrict is_prime) {
    is_prime[0] = is_prime[1] = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            for (int j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int n, int *restrict is_prime)
{
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            if (j > n) continue;

            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j <= n) {
                const int remaining = n - j;
                const int nstores = remaining / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)nstores);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), stride_bytes, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
