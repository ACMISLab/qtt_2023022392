/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5953
 * Dataset record id: teacher::codenet_ff111da432f9cb77_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff111da432f9cb77_simple_seed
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
char *fillDigit(const char *restrict s, char *restrict out, int L) {
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    int pad = L - len;
    pad = (pad > 0) ? pad : 0;

    int i = 0;
    int total = pad + len;
    while (i < total) {
        out[i] = (i < pad) ? '0' : s[i - pad];
        ++i;
    }
    out[total] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *fillDigit(const char *restrict s, char *restrict out, int L)
{
    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }

    int pad = L - len;
    if (pad < 0) pad = 0;

    int total = pad + len;

    size_t remaining0 = (size_t)pad;
    uint8_t *dst = (uint8_t *)out;
    while (remaining0) {
        size_t vl = __riscv_vsetvl_e8m8(remaining0);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
        __riscv_vse8_v_u8m8(dst, vz, vl);
        dst += vl;
        remaining0 -= vl;
    }

    size_t remaining1 = (size_t)len;
    const uint8_t *src = (const uint8_t *)s;
    while (remaining1) {
        size_t vl = __riscv_vsetvl_e8m8(remaining1);
        vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
        __riscv_vse8_v_u8m8(dst, v, vl);
        src += vl;
        dst += vl;
        remaining1 -= vl;
    }

    out[total] = '\0';
    return out;
}
