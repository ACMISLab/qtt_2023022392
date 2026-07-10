/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7114
 * Dataset record id: teacher::codenet_d58f33281b23eca1_simple_seed::grounded_direct_v1
 * sample_id: codenet_d58f33281b23eca1_simple_seed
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
void eratos(int n, int is_prime[]) {
    int i, j;
    for (i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) {
        is_prime[0] = 0;
    }
    if (n >= 1) {
        is_prime[1] = 0;
    }
    for (i = 2; i <= n / i; ++i) {
        if (is_prime[i]) {
            for (j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, int is_prime[])
{
    int i, j;

    if (n >= 0) {
        int32_t *p = (int32_t *)is_prime;
        size_t total = (size_t)((unsigned int)n + 1u);
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - idx);
            vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
            __riscv_vse32_v_i32m8(p + idx, vone, vl);
            idx += vl;
        }
    }

    if (n >= 0) {
        is_prime[0] = 0;
    }
    if (n >= 1) {
        is_prime[1] = 0;
    }

    for (i = 2; i <= n / i; ++i) {
        if (is_prime[i]) {
            for (j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
