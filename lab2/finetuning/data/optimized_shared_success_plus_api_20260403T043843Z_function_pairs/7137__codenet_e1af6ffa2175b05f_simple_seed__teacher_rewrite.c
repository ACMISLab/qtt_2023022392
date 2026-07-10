/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7137
 * Dataset record id: teacher::codenet_e1af6ffa2175b05f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e1af6ffa2175b05f_simple_seed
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
int simple_seed_sieve_collect(int n, unsigned char *restrict isprime, int *restrict ans) {
    int count = 0;
    for (int i = 2; i <= n; ++i) {
        if (isprime[i]) {
            ans[count++] = i;
            for (int j = i + i; j <= n; j += i) {
                isprime[j] = 0;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sieve_collect(int n, unsigned char *restrict isprime, int *restrict ans)
{
    int count = 0;
    if (n < 2) return 0;

    for (int i = 2; i <= n; ++i) {
        if (isprime[i]) {
            ans[count++] = i;

            int j = i + i;
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            while (j <= n) {
                size_t rem = (size_t)((n - j) / i + 1);
                size_t vl = __riscv_vsetvl_e8m1(rem);

                __riscv_vsse8_v_u8m1((uint8_t *)(isprime + j), byte_stride,
                                    __riscv_vmv_v_x_u8m1(0, vl), vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }

    return count;
}
