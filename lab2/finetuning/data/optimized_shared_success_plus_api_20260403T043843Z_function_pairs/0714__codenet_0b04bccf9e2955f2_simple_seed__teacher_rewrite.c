/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0714
 * Dataset record id: teacher::codenet_0b04bccf9e2955f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b04bccf9e2955f2_simple_seed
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
void init(unsigned char *restrict isprime, int c) {
    for (int i = 0; i < c; ++i) {
        isprime[i] = 1;
    }
    if (c > 0) isprime[0] = 0;
    if (c > 1) isprime[1] = 0;

    for (int i = 2; i < c; ++i) {
        if (isprime[i]) {
            int limit = (c - 1) / i;
            for (int j = 2; j <= limit; ++j) {
                isprime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init(unsigned char *restrict isprime, int c)
{
    if (c <= 0)
        return;

    int idx = 0;
    while (idx < c) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(c - idx));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(isprime + idx), ones, vl);
        idx += (int)vl;
    }

    isprime[0] = 0;
    if (c > 1)
        isprime[1] = 0;

    for (int i = 2; i < c; ++i) {
        if (isprime[i]) {
            int j = i + i;
            while (j < c) {
                size_t max_elems = (size_t)((c - j + i - 1) / i);
                size_t vl = __riscv_vsetvl_e8m1(max_elems);
                vuint8m1_t zeros = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(isprime + j), (ptrdiff_t)i, zeros, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
