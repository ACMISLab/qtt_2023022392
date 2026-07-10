/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5587
 * Dataset record id: teacher::codenet_dff1d31c4a64e3e6_simple_seed::grounded_direct_v1
 * sample_id: codenet_dff1d31c4a64e3e6_simple_seed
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
char *encode_sum_simple(int sum, char *s) {
    int co = 0;
    int len = 0;

    while (sum) {
        int a = sum % 10;

        if (a && co < 4) {
            char unit = (co == 0) ? 'i' : (co == 1) ? 'x' : (co == 2) ? 'c' : 'm';
            int i = len;
            while (i > 0) {
                s[i] = s[i - 1];
                --i;
            }
            s[0] = unit;
            ++len;
        }

        if (a > 1) {
            int i = len;
            while (i > 0) {
                s[i] = s[i - 1];
                --i;
            }
            s[0] = (char)('0' + a);
            ++len;
        }

        ++co;
        sum /= 10;
    }

    s[len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *encode_sum_simple(int sum, char *s)
{
    int co = 0;
    int len = 0;

    while (sum) {
        int a = sum % 10;

        if (a && co < 4) {
            char unit = (co == 0) ? 'i' : (co == 1) ? 'x' : (co == 2) ? 'c' : 'm';

            int i = len;
            while (i > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)i);
                int base = i - (int)vl;
                vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + base), vl);
                __riscv_vse8_v_u8m1((uint8_t *)(s + base + 1), v, vl);
                i = base;
            }

            s[0] = unit;
            ++len;
        }

        if (a > 1) {
            int i = len;
            while (i > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)i);
                int base = i - (int)vl;
                vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + base), vl);
                __riscv_vse8_v_u8m1((uint8_t *)(s + base + 1), v, vl);
                i = base;
            }

            s[0] = (char)('0' + a);
            ++len;
        }

        ++co;
        sum /= 10;
    }

    s[len] = '\0';
    return s;
}
