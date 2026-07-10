/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6065
 * Dataset record id: teacher::codenet_51154cefaf50d236_simple_seed::whitelist_strict_v1
 * sample_id: codenet_51154cefaf50d236_simple_seed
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
char *itos(int x, char *restrict s) {
    int len = 0;
    int t = x;

    while (t) {
        ++len;
        t /= 10;
    }

    s[len] = '\0';
    while (x) {
        s[--len] = (char)((x % 10) + '0');
        x /= 10;
    }

    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * itos(int x, char *restrict s)
{
    int len = 0;
    int t = x;

    while (t) {
        ++len;
        t /= 10;
    }

    s[len] = '\0';
    if (len <= 0) {
        return s;
    }

    uint8_t digits[16];

    int cur = x;
    int pos = len;
    while (cur) {
        digits[--pos] = (uint8_t)(cur % 10);
        cur /= 10;
    }

    size_t vl = __riscv_vsetvl_e8m1((size_t)len);
    vuint8m1_t v = __riscv_vle8_v_u8m1(digits, vl);
    v = __riscv_vadd_vx_u8m1(v, (uint8_t)'0', vl);
    __riscv_vse8_v_u8m1((uint8_t *)s, v, vl);

    return s;
}
