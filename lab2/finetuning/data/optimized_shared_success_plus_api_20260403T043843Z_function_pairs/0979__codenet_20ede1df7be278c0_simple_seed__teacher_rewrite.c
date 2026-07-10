/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0979
 * Dataset record id: teacher::codenet_20ede1df7be278c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_20ede1df7be278c0_simple_seed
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
char *rsplit(const char *restrict s, int n, int i, char *restrict temp) {
    if (i < 0) i = 0;
    if (i > n) i = n;

    int k = 0;
    for (int j = i; j < n; ++j) {
        temp[k++] = s[j];
    }
    for (int j = i - 1; j >= 0; --j) {
        temp[k++] = s[j];
    }
    temp[k] = '\0';
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * rsplit(const char *restrict s, int n, int i, char *restrict temp)
{
    if (n <= 0) {
        temp[0] = '\0';
        return temp;
    }

    if (i < 0) i = 0;
    if (i > n) i = n;

    const int suffix_len = n - i;
    const int prefix_len = i;

    int out = 0;
    if (suffix_len > 0) {
        const uint8_t *src = (const uint8_t *)(const void *)(s + i);
        uint8_t *dst = (uint8_t *)(void *)temp;
        int remaining = suffix_len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            out += (int)vl;
            remaining -= (int)vl;
        }
    }

    if (prefix_len > 0) {
        const uint8_t *src = (const uint8_t *)(const void *)(s + i - 1);
        uint8_t *dst = (uint8_t *)(void *)(temp + out);
        int remaining = prefix_len;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t v = __riscv_vlse8_v_u8m8(src, (ptrdiff_t)-1, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src -= vl;
            dst += vl;
            out += (int)vl;
            remaining -= (int)vl;
        }
    }

    temp[n] = '\0';
    return temp;
}
