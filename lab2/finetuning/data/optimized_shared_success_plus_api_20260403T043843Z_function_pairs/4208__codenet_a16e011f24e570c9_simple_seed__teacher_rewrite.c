/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4208
 * Dataset record id: teacher::codenet_a16e011f24e570c9_simple_seed::grounded_direct_v1
 * sample_id: codenet_a16e011f24e570c9_simple_seed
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
char *decode(int n, char *out) {
    char *p = out;
    const char *sym = "mcxi";

    for (int i = 0; i < 4; ++i) {
        int base = (i == 0) ? 1000 : (i == 1) ? 100 : (i == 2) ? 10 : 1;
        int a = n / base;

        if (a > 0) {
            if (a > 1) {
                int d = 1;
                while (d <= a / 10) {
                    d *= 10;
                }
                while (d > 0) {
                    *p++ = (char)('0' + (a / d));
                    a %= d;
                    d /= 10;
                }
            }
            *p++ = sym[i];
        }

        n %= base;
    }

    *p = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * decode(int n, char *out)
{
    int8_t codes[64];
    int len = 0;
    const char sym[4] = { 'm', 'c', 'x', 'i' };

    for (int i = 0; i < 4; ++i) {
        int base = (i == 0) ? 1000 : (i == 1) ? 100 : (i == 2) ? 10 : 1;
        int a = n / base;

        if (a > 0) {
            if (a > 1) {
                int d = 1;
                while (d <= a / 10) {
                    d *= 10;
                }
                while (d > 0) {
                    int digit = a / d;
                    codes[len++] = (int8_t)digit; /* store as ('0'+digit) - '0' */
                    a %= d;
                    d /= 10;
                }
            }
            codes[len++] = (int8_t)((unsigned char)sym[i] - (unsigned char)'0');
        }

        n %= base;
    }

    {
        int idx = 0;
        while (idx < len) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(len - idx));
            vint8m1_t v = __riscv_vle8_v_i8m1((const int8_t *)&codes[idx], vl);
            v = __riscv_vadd_vx_i8m1(v, (int8_t)'0', vl);
            __riscv_vse8_v_i8m1((int8_t *)&out[idx], v, vl);
            idx += (int)vl;
        }
    }

    out[len] = '\0';
    return out;
}
