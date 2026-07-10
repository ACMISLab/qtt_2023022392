/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0624
 * Dataset record id: teacher::codenet_01fefb258c9dac8b_simple_seed::grounded_direct_v1
 * sample_id: codenet_01fefb258c9dac8b_simple_seed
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
char *str(int n, int l, char *restrict s) {
    int len = 0;
    long long v = (long long)n;

    if (v < 0) {
        s[len] = '-';
        len += 1;
        v = -v;
    }

    long long p = 1;
    while (v / p >= 10) {
        p *= 10;
    }

    do {
        s[len] = (char)('0' + (int)(v / p));
        len += 1;
        v %= p;
        p /= 10;
    } while (p > 0);

    for (int i = len; i < l; ++i) {
        s[i] = '0';
    }

    int out_len = (l > len) ? l : len;
    s[out_len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *str(int n, int l, char *restrict s)
{
    int len = 0;
    long long v = (long long)n;

    if (v < 0) {
        s[len++] = '-';
        v = -v;
    }

    long long p = 1;
    while (v / p >= 10) {
        p *= 10;
    }

    do {
        s[len++] = (char)('0' + (int)(v / p));
        v %= p;
        p /= 10;
    } while (p > 0);

    if (l > len) {
        uint8_t *dst = (uint8_t *)(s + len);
        size_t remaining = (size_t)(l - len);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)'0', vl);
            __riscv_vse8_v_u8m8(dst, vz, vl);
            dst += vl;
            remaining -= vl;
        }
    }

    int out_len = (l > len) ? l : len;
    s[out_len] = '\0';
    return s;
}
