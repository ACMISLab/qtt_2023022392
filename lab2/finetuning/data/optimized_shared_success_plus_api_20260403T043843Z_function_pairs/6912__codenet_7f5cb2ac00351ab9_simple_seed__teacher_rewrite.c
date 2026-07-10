/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6912
 * Dataset record id: teacher::codenet_7f5cb2ac00351ab9_simple_seed::grounded_direct_v1
 * sample_id: codenet_7f5cb2ac00351ab9_simple_seed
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
void mark_non_primes(int *ifnprime, int MAX) {
    int i = 2;
    while (i * i <= MAX) {
        if (!ifnprime[i]) {
            int j = i * i;
            while (j <= MAX) {
                ifnprime[j] = 1;
                j += i;
            }
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(int *ifnprime, int MAX)
{
    int i = 2;
    while ((long long)i * (long long)i <= (long long)MAX) {
        if (!ifnprime[i]) {
            int j = i * i;
            long stride_bytes = (long)i * (long)sizeof(int);

            while (j <= MAX) {
                int remaining = (MAX - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
                vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
                __riscv_vsse32_v_i32m4((int32_t *)(ifnprime + j), stride_bytes, vone, vl);
                j += (int)((long long)vl * (long long)i);
            }
        }
        ++i;
    }
}
