/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3006
 * Dataset record id: teacher::codenet_6f7e7b2713ff8f82_simple_seed::grounded_direct_v1
 * sample_id: codenet_6f7e7b2713ff8f82_simple_seed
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
int init_primes(int n, unsigned char *restrict table, int *restrict prime) {
    int prime_count = 0;

    for (int i = 0; i < n; ++i) {
        table[i] = 1;
    }
    if (n > 0) table[0] = 0;
    if (n > 1) table[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (table[i]) {
            prime[prime_count++] = i;
            for (int j = i + i; j < n; j += i) {
                table[j] = 0;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int init_primes(int n, unsigned char *restrict table, int *restrict prime)
{
    int prime_count = 0;

    int i = 0;
    for (; i < n && (((unsigned long)(table + i)) & 3ul); ++i) {
        table[i] = 1;
    }

    int remaining = n - i;
    int word_count = remaining / 4;
    if (word_count > 0) {
        uint32_t * __attribute__((__may_alias__)) t32 = (uint32_t *)(table + i);
        int w = 0;
        while (w < word_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - w));
            vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
            __riscv_vse32_v_i32m1((int32_t *)(t32 + w), v, vl);
            w += (int)vl;
        }
        i += word_count * 4;
    }

    for (; i < n; ++i) {
        table[i] = 1;
    }

    if (n > 0) table[0] = 0;
    if (n > 1) table[1] = 0;

    for (int p = 2; p < n; ++p) {
        if (table[p]) {
            prime[prime_count++] = p;
            for (int j = p + p; j < n; j += p) {
                table[j] = 0;
            }
        }
    }

    return prime_count;
}
