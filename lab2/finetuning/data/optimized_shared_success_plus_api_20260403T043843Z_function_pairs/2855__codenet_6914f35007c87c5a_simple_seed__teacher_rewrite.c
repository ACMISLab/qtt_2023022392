/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2855
 * Dataset record id: teacher::codenet_6914f35007c87c5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_6914f35007c87c5a_simple_seed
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
char *simple_seed(int n, int L, char *restrict out) {
    unsigned int mag = (n < 0) ? (unsigned int)(-(n + 1)) + 1U : (unsigned int)n;
    unsigned int t = mag;
    int digits = 1;
    while (t >= 10U) {
        t /= 10U;
        ++digits;
    }

    int sign = (n < 0) ? 1 : 0;
    int raw_len = digits + sign;
    int total = (L > raw_len) ? L : raw_len;

    int i = 0;
    while (i < total) {
        out[i] = '0';
        ++i;
    }
    out[total] = '\0';

    i = total - 1;
    while (i >= total - digits) {
        out[i] = (char)('0' + (mag % 10U));
        mag /= 10U;
        --i;
    }

    if (sign) {
        out[total - digits - 1] = '-';
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *simple_seed(int n, int L, char *restrict out)
{
    unsigned int mag = (n < 0) ? (unsigned int)(-(n + 1)) + 1U : (unsigned int)n;
    unsigned int t = mag;
    int digits = 1;
    while (t >= 10U) {
        t /= 10U;
        ++digits;
    }

    int sign = (n < 0) ? 1 : 0;
    int raw_len = digits + sign;
    int total = (L > raw_len) ? L : raw_len;

    unsigned char *p = (unsigned char *)out;
    size_t nbytes = (size_t)total;
    while (nbytes) {
        size_t vl = __riscv_vsetvl_e8m8(nbytes);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((unsigned char)'0', vl);
        __riscv_vse8_v_u8m8(p, vz, vl);
        p += vl;
        nbytes -= vl;
    }
    out[total] = '\0';

    for (int i = total - 1, start = total - digits; i >= start; --i) {
        out[i] = (char)('0' + (mag % 10U));
        mag /= 10U;
    }

    if (sign) {
        out[total - digits - 1] = '-';
    }

    return out;
}
