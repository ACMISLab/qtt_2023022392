/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7204
 * Dataset record id: teacher::codenet_ffe0a33a8dda5c51_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ffe0a33a8dda5c51_simple_seed
 * split: val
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
char *myitoa(int n, char *restrict out) {
    int len = 0;
    while (n > 0) {
        out[len] = (char)((n % 10) + '0');
        ++len;
        n /= 10;
    }
    if (len == 0) {
        out[0] = '0';
        out[1] = '\0';
        return out;
    }
    int i = 0;
    int j = len - 1;
    while (i < j) {
        char tmp = out[i];
        out[i] = out[j];
        out[j] = tmp;
        ++i;
        --j;
    }
    out[len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *myitoa(int n, char *restrict out)
{
    if (n <= 0) {
        out[0] = '0';
        out[1] = '\0';
        return out;
    }

    char digits_rev[16];
    int len = 0;
    uint32_t x = (uint32_t)n;

    while (x > 0) {
        uint32_t q = (uint32_t)(((uint64_t)x * 0xCCCCCCCDu) >> 35);
        uint32_t r = x - q * 10u;
        digits_rev[len++] = (char)('0' + (char)r);
        x = q;
    }

    for (int i = 0; i < len;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(len - i));
        const uint8_t *base = (const uint8_t *)(digits_rev + (len - 1 - i));
        vuint8m8_t v = __riscv_vlse8_v_u8m8(base, -1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)out + i, v, vl);
        i += (int)vl;
    }

    out[len] = '\0';
    return out;
}
