/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5417
 * Dataset record id: teacher::codenet_d78b702f76b3f4d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_d78b702f76b3f4d9_simple_seed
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
void seive(unsigned char *restrict isPrime, int max_size) {
    for (int i = 0; i < max_size; ++i) {
        isPrime[i] = 1u;
    }
    if (max_size > 0) isPrime[0] = 0u;
    if (max_size > 1) isPrime[1] = 0u;
    for (int i = 2; i * i < max_size; ++i) {
        int start = isPrime[i] ? (i << 1) : max_size;
        for (int j = start; j < max_size; j += i) {
            isPrime[j] = 0u;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seive(unsigned char *restrict isPrime, int max_size)
{
    if (max_size <= 0) {
        return;
    }

    int i = 0;
    uintptr_t addr = (uintptr_t)isPrime;
    while (i < max_size && (addr & 3u) != 0u) {
        isPrime[i] = 1u;
        ++i;
        ++addr;
    }

    int remaining = max_size - i;
    int n32 = remaining >> 2;
    int32_t *p32 = (int32_t *)(void *)(isPrime + i);

    for (int w = 0; w < n32; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n32 - w));
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
        __riscv_vse32_v_i32m1(p32 + w, v, vl);
        w += (int)vl;
    }

    i += (n32 << 2);
    for (; i < max_size; ++i) {
        isPrime[i] = 1u;
    }

    isPrime[0] = 0u;
    if (max_size > 1) {
        isPrime[1] = 0u;
    }

    for (int p = 2; p * p < max_size; ++p) {
        const int start = isPrime[p] ? (p << 1) : max_size;
        if (start < max_size) {
            size_t count = (size_t)((max_size - start + p - 1) / p);
            unsigned char *ptr = isPrime + start;
            const long stride = (long)p;
            while (count) {
                const size_t vl = __riscv_vsetvl_e8m1(count);
                const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(void *)ptr, stride, vzero, vl);
                ptr += vl * (size_t)p;
                count -= vl;
            }
        }
    }
}
