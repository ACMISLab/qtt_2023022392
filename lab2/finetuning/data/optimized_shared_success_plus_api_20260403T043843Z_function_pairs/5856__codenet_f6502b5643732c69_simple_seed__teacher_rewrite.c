/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5856
 * Dataset record id: teacher::codenet_f6502b5643732c69_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6502b5643732c69_simple_seed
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
void sort_desc_chars(char *s, int n) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (s[j] > s[i]) {
                char t = s[i];
                s[i] = s[j];
                s[j] = t;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort_desc_chars(char *s, int n)
{
    if (n <= 1) return;

    unsigned int counts[256];
    for (int i = 0; i < 256; ++i) counts[i] = 0u;

    const unsigned char *us = (const unsigned char *)s;
    for (int i = 0; i < n; ++i) {
        counts[us[i]] += 1u;
    }

    unsigned char *dst = (unsigned char *)s;

#ifndef __CHAR_UNSIGNED__
    for (int sv = 127; sv >= -128; --sv) {
        unsigned char uc = (unsigned char)(signed char)sv;
        unsigned int cnt = counts[uc];
        while (cnt) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)cnt);
            vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)uc, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            dst += vl;
            cnt -= (unsigned int)vl;
        }
    }
#else
    for (int v = 255; v >= 0; --v) {
        unsigned char uc = (unsigned char)v;
        unsigned int cnt = counts[uc];
        while (cnt) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)cnt);
            vuint8m8_t vec = __riscv_vmv_v_x_u8m8((uint8_t)uc, vl);
            __riscv_vse8_v_u8m8(dst, vec, vl);
            dst += vl;
            cnt -= (unsigned int)vl;
        }
    }
#endif
}
