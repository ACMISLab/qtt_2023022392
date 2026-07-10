/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3512
 * Dataset record id: teacher::codenet_8632169ad2ffff02_simple_seed::grounded_direct_v1
 * sample_id: codenet_8632169ad2ffff02_simple_seed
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
void copy_cstr_scalar(char *restrict to, const char *restrict str) {
    for (int i = 0; str[i] != '\0'; ++i) {
        to[i] = str[i];
        to[i + 1] = '\0';
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_cstr_scalar(char *restrict to, const char *restrict str)
{
    size_t len = 0;
    while (str[len] != '\0') {
        ++len;
    }

    size_t total = len + 1;
    const uint8_t *src = (const uint8_t *)(const void *)str;
    uint8_t *dst = (uint8_t *)(void *)to;

    size_t remaining = total;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e8m8(remaining);
        vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
        __riscv_vse8_v_u8m8(dst, v, vl);
        src += vl;
        dst += vl;
        remaining -= vl;
    }
}
