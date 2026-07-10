/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2418
 * Dataset record id: teacher::codenet_57b3fd72f902696c_simple_seed::grounded_direct_v1
 * sample_id: codenet_57b3fd72f902696c_simple_seed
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
char *simple_seed_pad_zeros(long long a, int l, char *restrict out) {
    unsigned long long mag = (a < 0) ? (unsigned long long)(-(a + 1LL)) + 1ULL : (unsigned long long)a;
    unsigned long long t = mag;
    int digits = 0;
    do {
        ++digits;
        t /= 10ULL;
    } while (t != 0ULL);

    int sign = (a < 0) ? 1 : 0;
    int base_len = digits + sign;
    int n = (l > base_len) ? l : base_len;
    int prefix = n - base_len;

    int i = 0;
    while (i < prefix) {
        out[i] = '0';
        ++i;
    }
    if (sign) {
        out[i] = '-';
        ++i;
    }

    out[n] = '\0';
    int j = n - 1;
    t = mag;
    do {
        out[j] = (char)('0' + (t % 10ULL));
        t /= 10ULL;
        --j;
    } while (t != 0ULL);

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *simple_seed_pad_zeros(long long a, int l, char *restrict out)
{
    unsigned long long mag = (a < 0) ? (unsigned long long)(-(a + 1LL)) + 1ULL : (unsigned long long)a;
    unsigned long long t = mag;
    int digits = 0;
    do {
        ++digits;
        t /= 10ULL;
    } while (t != 0ULL);

    int sign = (a < 0) ? 1 : 0;
    int base_len = digits + sign;
    int n = (l > base_len) ? l : base_len;
    int prefix = n - base_len;

    unsigned char *uout = (unsigned char *)out;
    for (int i = 0; i < prefix; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(prefix - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((unsigned char)'0', vl);
        __riscv_vse8_v_u8m8(uout + i, vz, vl);
        i += (int)vl;
    }

    if (sign) {
        out[prefix] = '-';
    }

    out[n] = '\0';
    int j = n - 1;
    t = mag;
    do {
        out[j] = (char)('0' + (t % 10ULL));
        t /= 10ULL;
        --j;
    } while (t != 0ULL);

    return out;
}
