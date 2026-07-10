/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5669
 * Dataset record id: teacher::codenet_e69cb0b1927fc228_simple_seed::grounded_direct_v1
 * sample_id: codenet_e69cb0b1927fc228_simple_seed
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
char *itos(int t, const char *m[4], char *ret) {
    int p = 1000;
    int i = 0;
    int k = 0;
    while (p > 0 && i < 4) {
        int q = t / p;
        if (q == 1) {
            const char *s = m[i];
            while (*s) {
                ret[k++] = *s++;
            }
        } else if (q != 0) {
            ret[k++] = (char)('0' + q);
            {
                const char *s = m[i];
                while (*s) {
                    ret[k++] = *s++;
                }
            }
        }
        t %= p;
        p /= 10;
        ++i;
    }
    ret[k] = '\0';
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *itos(int t, const char *m[4], char *ret)
{
    int p = 1000;
    int i = 0;
    int k = 0;

    while (p > 0 && i < 4) {
        int q = t / p;

        if (q != 0) {
            if (q != 1) {
                ret[k++] = (char)('0' + q);
            }

            const char *s = m[i];
            size_t len = 0;
            while (s[len]) {
                ++len;
            }

            const unsigned char *src = (const unsigned char *)s;
            unsigned char *dst = (unsigned char *)(ret + k);
            size_t j = 0;
            while (j < len) {
                size_t vl = __riscv_vsetvl_e8m8(len - j);
                vuint8m8_t v = __riscv_vle8_v_u8m8(src + j, vl);
                __riscv_vse8_v_u8m8(dst + j, v, vl);
                j += vl;
            }

            k += (int)len;
        }

        t %= p;
        p /= 10;
        ++i;
    }

    ret[k] = '\0';
    return ret;
}
