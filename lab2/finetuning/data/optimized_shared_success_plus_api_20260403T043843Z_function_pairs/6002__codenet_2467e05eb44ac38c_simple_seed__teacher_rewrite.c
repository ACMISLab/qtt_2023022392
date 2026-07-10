/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6002
 * Dataset record id: teacher::codenet_2467e05eb44ac38c_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2467e05eb44ac38c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_composites(int n, int *prime) {
    if (n >= 0) prime[0] = 0;
    if (n >= 1) prime[1] = 0;
    for (int i = 2; i * i <= n; ++i) {
        if (prime[i]) {
            for (int j = i + i; j <= n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int n, int *prime)
{
    if (n >= 0) prime[0] = 0;
    if (n >= 1) prime[1] = 0;
    for (int i = 2; (long long)i * (long long)i <= (long long)n; ++i) {
        if (prime[i]) {
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            for (int j = i + i; j <= n;) {
                int remaining = (n - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                __riscv_vsse32_v_i32m1(prime + j, byte_stride, __riscv_vmv_v_x_i32m1(0, vl), vl);
                j += (int)vl * i;
            }
        }
    }
}
