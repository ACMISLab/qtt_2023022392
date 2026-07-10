/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2156
 * Dataset record id: teacher::codenet_4e25f963a3ffd573_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e25f963a3ffd573_simple_seed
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
void sieve_simple(int max_n, unsigned char *restrict is_p) {
    for (int i = 2; i <= max_n; ++i) {
        is_p[i] = 1;
    }
    for (int i = 2; i <= max_n / i; ++i) {
        if (is_p[i]) {
            for (int j = i + i; j <= max_n; j += i) {
                is_p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_simple(int max_n, unsigned char *restrict is_p)
{
    if (max_n < 2) {
        return;
    }

    unsigned char *p = is_p + 2;
    size_t len = (size_t)(max_n - 1);

    while (len != 0 && (((uintptr_t)p) & 3u) != 0u) {
        *p++ = (unsigned char)1;
        --len;
    }

    size_t words = len >> 2;
    int32_t *p32 = (int32_t *)(void *)p;
    const int32_t pat = (int32_t)0x01010101u;

    for (size_t i = 0; i < words; ) {
        size_t vl = __riscv_vsetvl_e32m1(words - i);
        vint32m1_t vpat = __riscv_vmv_v_x_i32m1(pat, vl);
        __riscv_vse32_v_i32m1(p32 + i, vpat, vl);
        i += vl;
    }

    p = (unsigned char *)(void *)(p32 + words);
    len &= 3u;
    while (len != 0) {
        *p++ = (unsigned char)1;
        --len;
    }

    for (int i = 2; i <= max_n / i; ++i) {
        if (is_p[i]) {
            int remaining = max_n / i - 1;
            unsigned char *base = is_p + (i + i);
            const ptrdiff_t stride = (ptrdiff_t)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(void *)base, stride, vzero, vl);
                base += (ptrdiff_t)vl * stride;
                remaining -= (int)vl;
            }
        }
    }
}
