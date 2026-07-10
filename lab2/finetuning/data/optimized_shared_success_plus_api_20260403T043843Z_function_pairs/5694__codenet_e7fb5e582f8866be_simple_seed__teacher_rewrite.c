/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5694
 * Dataset record id: teacher::codenet_e7fb5e582f8866be_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7fb5e582f8866be_simple_seed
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
void sieve_mark(unsigned char *restrict p, int max) {
    if (max <= 0) {
        return;
    }
    p[0] = 0;
    if (max > 1) {
        p[1] = 0;
    }
    for (int i = 2; i < max; ++i) {
        p[i] = 1;
    }
    for (int i = 2; i < max && i <= max / i + 1; ++i) {
        if (p[i]) {
            for (int j = i * 2; j < max; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(unsigned char *restrict p, int max)
{
    if (max <= 0) {
        return;
    }

    p[0] = 0;
    if (max > 1) {
        p[1] = 0;
    }

    if (max > 2) {
        unsigned char *dst = p + 2;
        size_t n = (size_t)(max - 2);
        while (n) {
            size_t vl = __riscv_vsetvl_e8m1(n);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(void *)dst, vone, vl);
            dst += vl;
            n -= vl;
        }
    }

    for (int k = 2; k < max && k <= max / k + 1; ++k) {
        if (p[k]) {
            int j = k * 2;
            if (j >= max) {
                continue;
            }

            size_t cnt = (size_t)((max - j + k - 1) / k);
            unsigned char *base = p + j;
            ptrdiff_t stride = (ptrdiff_t)k;
            while (cnt) {
                size_t vl = __riscv_vsetvl_e8m1(cnt);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(void *)base, stride, vzero, vl);
                base += vl * (size_t)k;
                cnt -= vl;
            }
        }
    }
}
