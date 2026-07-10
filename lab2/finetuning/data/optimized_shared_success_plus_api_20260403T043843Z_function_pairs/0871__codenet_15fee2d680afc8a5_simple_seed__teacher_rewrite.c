/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0871
 * Dataset record id: teacher::codenet_15fee2d680afc8a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_15fee2d680afc8a5_simple_seed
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
int format_padded_value(long long value, int L, char *restrict base) {
    unsigned long long mag = (value < 0) ? (unsigned long long)(-(value + 1LL)) + 1ULL : (unsigned long long)value;
    unsigned long long t = mag;
    unsigned long long pow10 = 1ULL;
    int mag_digits = 1;
    int idx = 0;
    int signed_len;
    int pad;

    if (L < 0) {
        L = 0;
    }

    while (t >= 10ULL) {
        t /= 10ULL;
        pow10 *= 10ULL;
        ++mag_digits;
    }

    signed_len = mag_digits + (value < 0 ? 1 : 0);
    pad = (L > signed_len) ? (L - signed_len) : 0;

    while (pad > 0) {
        base[idx++] = '0';
        --pad;
    }

    if (value < 0) {
        base[idx++] = '-';
    }

    while (pow10 > 0ULL) {
        base[idx++] = (char)('0' + (mag / pow10) % 10ULL);
        pow10 /= 10ULL;
    }

    base[idx] = '\0';
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int format_padded_value(long long value, int L, char *restrict base)
{
    unsigned long long mag = (value < 0) ? (unsigned long long)(-(value + 1LL)) + 1ULL : (unsigned long long)value;
    unsigned long long t = mag;
    unsigned long long pow10 = 1ULL;
    int mag_digits = 1;
    int idx = 0;
    int signed_len;
    int pad;

    if (L < 0) {
        L = 0;
    }

    while (t >= 10ULL) {
        t /= 10ULL;
        pow10 *= 10ULL;
        ++mag_digits;
    }

    signed_len = mag_digits + (value < 0 ? 1 : 0);
    pad = (L > signed_len) ? (L - signed_len) : 0;

    if (pad > 0) {
        char *p = base;
        int remaining = pad;

        while (remaining > 0 && (((uintptr_t)p) & 7u)) {
            *p++ = '0';
            ++idx;
            --remaining;
        }

        if (remaining >= 8) {
            size_t n64 = (size_t)remaining >> 3;
            int64_t *p64 = (int64_t *)p;
            const int64_t zword = (int64_t)0x3030303030303030LL;

            while (n64 > 0) {
                size_t vl = __riscv_vsetvl_e64m8(n64);
                vint64m8_t vz = __riscv_vmv_v_x_i64m8(zword, vl);
                __riscv_vse64_v_i64m8(p64, vz, vl);
                p64 += vl;
                n64 -= vl;
            }

            p = (char *)p64;
            idx += (remaining & ~7);
            remaining &= 7;
        }

        while (remaining > 0) {
            *p++ = '0';
            ++idx;
            --remaining;
        }
    }

    if (value < 0) {
        base[idx++] = '-';
    }

    while (pow10 > 0ULL) {
        base[idx++] = (char)('0' + (mag / pow10) % 10ULL);
        pow10 /= 10ULL;
    }

    base[idx] = '\0';
    return idx;
}
