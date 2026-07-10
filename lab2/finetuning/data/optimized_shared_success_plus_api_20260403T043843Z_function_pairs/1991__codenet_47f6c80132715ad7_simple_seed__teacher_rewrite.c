/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1991
 * Dataset record id: teacher::codenet_47f6c80132715ad7_simple_seed::grounded_direct_v1
 * sample_id: codenet_47f6c80132715ad7_simple_seed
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
int simple_seed_left_pad_and_scale10(const char *restrict s, int s_len, int l, char *restrict out) {
    int b = 1;
    int pad = 0;
    int cur_len = s_len;

    while (cur_len < l) {
        ++pad;
        ++cur_len;
    }

    int total_len = s_len + pad;
    for (int i = 0; i < total_len; ++i) {
        out[i] = (i < pad) ? '0' : s[i - pad];
    }
    out[total_len] = '\0';

    for (int i = 0; i < l - 1; ++i) {
        b *= 10;
    }

    return b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_left_pad_and_scale10(const char *restrict s, int s_len, int l, char *restrict out)
{
    int pad = (s_len < l) ? (l - s_len) : 0;
    int total_len = s_len + pad;

    {
        unsigned char *dst = (unsigned char *)out;
        size_t remaining = (size_t)pad;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((unsigned char)'0', vl);
            __riscv_vse8_v_u8m8(dst, vfill, vl);
            dst += vl;
            remaining -= vl;
        }
    }

    {
        const unsigned char *src = (const unsigned char *)s;
        unsigned char *dst = (unsigned char *)(out + pad);
        size_t remaining = (size_t)s_len;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            remaining -= vl;
        }
    }

    out[total_len] = '\0';

    int b = 1;
    int e = l - 1;
    while (e >= 2) {
        b *= 100;
        e -= 2;
    }
    if (e) b *= 10;
    return b;
}
