/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7191
 * Dataset record id: teacher::codenet_a8bd0298b7070f37_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a8bd0298b7070f37_simple_seed
 * split: val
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
void mark_multiples(int n, int i, unsigned char *prime) {
    for (int j = i * 2; j <= n; j += i) {
        prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples(int n, int i, unsigned char *prime)
{
    int j = i * 2;

    while (j <= n) {
        int count = (n - j) / i + 1;
        size_t vl = __riscv_vsetvl_e8m1((size_t)count);
        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)(prime + j), (ptrdiff_t)i, vzero, vl);
        j += (int)vl * i;
    }
}
