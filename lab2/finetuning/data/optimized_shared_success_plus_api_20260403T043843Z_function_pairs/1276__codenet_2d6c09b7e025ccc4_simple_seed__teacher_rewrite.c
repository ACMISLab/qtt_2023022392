/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1276
 * Dataset record id: teacher::codenet_2d6c09b7e025ccc4_simple_seed::grounded_direct_v1
 * sample_id: codenet_2d6c09b7e025ccc4_simple_seed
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
void pad_and_sort_string(char *s, int n, int L)
{
    while (n < L) {
        s[n] = '0';
        ++n;
    }
    s[n] = '\0';
    int i = 1;
    while (i < n) {
        if (i == 0 || s[i - 1] <= s[i]) {
            ++i;
        } else {
            char t = s[i];
            s[i] = s[i - 1];
            s[i - 1] = t;
            --i;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pad_and_sort_string(char *s, int n, int L)
{
    int final_n = n;
    if (final_n < L) final_n = L;

    if (final_n <= 0) {
        s[0] = '\0';
        return;
    }

    int counts[256];
    for (int i = 0; i < 256; ++i) counts[i] = 0;

    int signed_char = ((char)0xff < 0);

    for (int i = 0; i < n; ++i) {
        unsigned idx = signed_char ? (unsigned)((int)(signed char)s[i] + 128) : (unsigned)(unsigned char)s[i];
        counts[idx]++;
    }

    if (n < final_n) {
        unsigned idx0 = signed_char ? (unsigned)((int)(signed char)'0' + 128) : (unsigned)(unsigned char)'0';
        counts[idx0] += (final_n - n);
    }

    int out_pos = 0;
    uint8_t *out = (uint8_t *)s;

    for (unsigned idx = 0; idx < 256; ++idx) {
        int remaining = counts[idx];
        if (remaining <= 0) continue;

        uint8_t byte = signed_char ? (uint8_t)((int)idx - 128) : (uint8_t)idx;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t vv = __riscv_vmv_v_x_u8m8(byte, vl);
            __riscv_vse8_v_u8m8(out + out_pos, vv, vl);
            out_pos += (int)vl;
            remaining -= (int)vl;
        }
    }

    s[final_n] = '\0';
}
