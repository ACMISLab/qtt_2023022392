/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6262
 * Dataset record id: teacher::codenet_d1d09109f3aca8f0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d1d09109f3aca8f0_simple_seed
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
int toStr(int x, char *restrict s) {
    int len = 0;
    while (x > 0) {
        s[len] = (char)(x % 10 + '0');
        ++len;
        x /= 10;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        char t = s[i];
        s[i] = s[j];
        s[j] = t;
        ++i;
        --j;
    }

    s[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toStr(int x, char *restrict s)
{
    int len = 0;
    if (x <= 0) {
        s[0] = '\0';
        return 0;
    }

    uint8_t digits[16];
    while (x > 0) {
        digits[len] = (uint8_t)(x % 10);
        ++len;
        x /= 10;
    }

    size_t out = 0;
    while (out < (size_t)len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)len - out);
        const uint8_t *base = digits + (len - 1 - (int)out);
        vuint8m1_t vdig = __riscv_vlse8_v_u8m1(base, -1, vl);
        vdig = __riscv_vadd_vx_u8m1(vdig, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)s + out, vdig, vl);
        out += vl;
    }

    s[len] = '\0';
    return len;
}
